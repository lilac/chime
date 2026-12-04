//! Host FFT log-mel front-end shared by every non-MLX backend (ownership: WS-V1).
//!
//! [`host_log_mel`] is the host-side twin of `WhisperMelExtractor::extract_with_max`
//! (`mel_mlx.rs`, which runs the transform on the GPU with MLX `rfft`): same inputs, same output
//! layout, same edge cases, with no tensor library and no third-party FFT.
//!
//! Pipeline (all interfaces are `f32`, as in the MLX extractor):
//!
//! 1. reflect-pad 200 samples on each side (`mel::reflect_index*`: the reflection folds with period
//!    `2 (n - 1)`, so inputs shorter than the pad work and a single sample pads with itself);
//! 2. frames of 400 samples at hop 160, `max(n / 160, 1)` of them (the last STFT frame is dropped),
//!    each multiplied by the periodic Hann window in `f32`;
//! 3. a 400-point real FFT and the 201-bin power spectrum `re^2 + im^2`;
//! 4. projection on the Slaney filterbank `[201, 128]` of `mel::build_slaney_mel_filters`;
//! 5. `log10(max(mel, 1e-10))`, floor at `max - 8`, `(x + 4) / 4`; `log10_max` is the maximum of
//!    the log10 spectrogram (the loudness statistic of the streaming audio cache).
//!
//! # Numerics
//!
//! The FFT, the power spectrum and the mel projection run in `f64` and are rounded to `f32` once,
//! where the MLX extractor has its first `f32` array (the mel energies). The windowed frames are
//! the very same `f32` products the MLX extractor feeds to `rfft`, so this implementation differs
//! from the real engine only by that engine's own `f32` rounding (FFT, power, GEMM, `log10`),
//! which is largest in near-silent mel bins where `log10` amplifies the FFT's
//! (`golden/voice/tolerances.json`, kind `real_mel`: 1.6e-4 at worst on the 14 real clips).
//!
//! The real transform is folded into a 200-point complex FFT (`200 = 8 * 25`, radix 8 then two
//! radix-5 stages) plus an O(n) split, and the filterbank is applied as the sparse matrix it is
//! (394 non-zero weights of 25,728: one to nine bins per filter, none at DC and Nyquist; the zero
//! weights of the dense `f32` GEMM contribute exactly `0` there too). Nothing here allocates per
//! frame.
//!
//! # Non-finite input
//!
//! Like the MLX extractor (its `maximum` and `max` propagate NaN), one NaN anywhere in the
//! spectrogram turns the whole output and `log10_max` into NaN; no input can make this panic.

use std::{
    f64::consts::{FRAC_1_SQRT_2, PI},
    ops::{Add, Mul, Sub},
    sync::OnceLock,
};

use crate::mel::{
    HOP_LENGTH, N_FFT, NUM_MEL_BINS, build_slaney_mel_filters, reflect_index, reflect_index_right,
};

/// One-sided bins of the 400-point real FFT.
const N_FREQS: usize = N_FFT / 2 + 1;
/// Reflect padding on each side of the signal (`center = True` STFT).
const PAD: usize = N_FFT / 2;
/// Length of the complex FFT the real transform is folded into.
const HALF: usize = N_FFT / 2;
/// First radix of `HALF = 8 * 25`.
const RADIX_A: usize = 8;
/// Second radix of `HALF = 8 * 25` (itself `5 * 5`).
const RADIX_B: usize = 25;
/// `mel_mlx.rs`: the `f32` scalar of `maximum(mel, 1e-10)`.
const MEL_FLOOR: f32 = 1e-10;
/// `mel_mlx.rs`: dynamic range (in log10 units) kept below the loudest bin.
const DYNAMIC_RANGE_LOG10: f32 = 8.0;
/// `log10_max` the MLX extractor reports for an empty input.
const EMPTY_LOG10_MAX: f32 = -10.0;

/// Log-mel spectrogram of one utterance, `[n_mels, n_frames]` row-major.
///
/// The layout and value range are those of `WhisperMelExtractor::extract_with_max`: a backend turns
/// `data` into its device tensor with shape `(n_mels, n_frames)` and, as the MLX engine does,
/// casts it to the encoder dtype there.
#[derive(Debug, Clone, PartialEq)]
pub struct HostMel {
    /// Normalized log-mel values `(max(log10(mel), max - 8) + 4) / 4`, row-major `[n_mels,
    /// n_frames]` (`data[m * n_frames + t]`).
    pub data: Vec<f32>,
    /// Number of mel bins (always 128).
    pub n_mels: usize,
    /// Number of 10 ms frames: `max(n_samples / 160, 1)`, `0` for an empty input.
    pub n_frames: usize,
    /// Maximum of the log10 mel spectrogram before flooring (`-10.0` for silence and for an empty
    /// input): the statistic the streaming audio cache compares against its 0.05 threshold.
    pub log10_max: f32,
}

/// Computes the Whisper-style 128-bin log-mel spectrogram of 16 kHz mono PCM on the host.
///
/// Equivalent to `WhisperMelExtractor::extract_with_max` (see the module documentation for the
/// exact pipeline and the numerics). An empty `pcm_16k` yields a `[128, 0]` spectrogram and
/// `log10_max = -10.0`. The first call builds the filterbank and FFT tables (a few hundred
/// microseconds); later calls only read them, so the function is safe to call from any thread.
#[must_use]
pub fn host_log_mel(pcm_16k: &[f32]) -> HostMel {
    if pcm_16k.is_empty() {
        return HostMel {
            data: Vec::new(),
            n_mels: NUM_MEL_BINS,
            n_frames: 0,
            log10_max: EMPTY_LOG10_MAX,
        };
    }
    let tables = tables();
    let padded = reflect_pad(pcm_16k);
    let n_frames = frame_count(padded.len());

    // Pass 1: log10 of every mel energy, written straight into the `[n_mels, n_frames]` layout
    // (the 128 hot cache lines of one frame stay in L1), tracking the global maximum.
    let mut data = vec![0.0_f32; NUM_MEL_BINS * n_frames];
    let mut scratch = Scratch::new();
    let mut max_log10 = f32::NEG_INFINITY;
    let mut saw_nan = false;
    for f in 0..n_frames {
        tables.analyse(
            &padded[f * HOP_LENGTH..f * HOP_LENGTH + N_FFT],
            &mut scratch,
        );
        for (m, &mel) in scratch.mel.iter().enumerate() {
            let l = log10_of_mel(mel);
            data[m * n_frames + f] = l;
            if l > max_log10 {
                max_log10 = l;
            }
            saw_nan |= l.is_nan();
        }
    }
    if saw_nan {
        // MLX `max` / `maximum` propagate NaN: the floor becomes NaN and so does every value.
        data.fill(f32::NAN);
        return HostMel {
            data,
            n_mels: NUM_MEL_BINS,
            n_frames,
            log10_max: f32::NAN,
        };
    }

    // Pass 2: floor at `max - 8`, then `(x + 4) / 4` (the same `f32` operations, in the same order,
    // as `mel_mlx.rs`).
    let floor = max_log10 - DYNAMIC_RANGE_LOG10;
    for v in &mut data {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
    HostMel {
        data,
        n_mels: NUM_MEL_BINS,
        n_frames,
        log10_max: max_log10,
    }
}

/// `log10(max(mel, 1e-10))` on an `f32` mel energy, the way the MLX extractor computes it.
///
/// `mel < floor` is false for NaN, so NaN survives the clamp (MLX `maximum` propagates it).
#[allow(clippy::cast_possible_truncation)] // the MLX mel energies are `f32`: round once, here
fn log10_of_mel(mel: f64) -> f32 {
    let mel = mel as f32;
    (if mel < MEL_FLOOR { MEL_FLOOR } else { mel }).log10()
}

/// Reflect-pads `pcm` (non-empty) by `PAD` samples on each side, exactly as `mel_mlx.rs` does.
fn reflect_pad(pcm: &[f32]) -> Vec<f32> {
    let n = pcm.len();
    let mut padded = Vec::with_capacity(n + 2 * PAD);
    padded.extend((1..=PAD).rev().map(|i| pcm[reflect_index(i, n)]));
    padded.extend_from_slice(pcm);
    padded.extend((1..=PAD).map(|i| pcm[reflect_index_right(n, i)]));
    padded
}

/// Number of STFT frames kept for a padded signal of `padded_len` samples: the last frame is
/// dropped (`stft[:, :-1]`) and at least one frame is always produced.
const fn frame_count(padded_len: usize) -> usize {
    let total = padded_len.saturating_sub(N_FFT) / HOP_LENGTH + 1;
    let kept = total.saturating_sub(1);
    if kept == 0 { 1 } else { kept }
}

/// Everything that does not depend on the signal, built once per process.
#[derive(Debug)]
struct Tables {
    /// Periodic Hann window, computed in `f64` and stored as `f32` (`mel_mlx.rs`).
    hann: [f32; N_FFT],
    fft: RealFft400,
    bank: SparseMelBank,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(Tables::new)
}

impl Tables {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn new() -> Self {
        let mut hann = [0.0_f32; N_FFT];
        for (n, w) in hann.iter_mut().enumerate() {
            *w = (0.5 * (1.0 - (2.0 * PI * (n as f64) / (N_FFT as f64)).cos())) as f32;
        }
        Self {
            hann,
            fft: RealFft400::new(),
            bank: SparseMelBank::new(),
        }
    }

    /// One frame of `N_FFT` samples to its windowed spectrum, power spectrum and mel energies, left
    /// in `s` (all `f64`).
    fn analyse(&self, frame: &[f32], s: &mut Scratch) {
        debug_assert_eq!(frame.len(), N_FFT);
        for ((x, &v), &w) in s.x.iter_mut().zip(frame).zip(&self.hann) {
            *x = f64::from(v * w); // the same `f32` product the MLX extractor feeds to `rfft`
        }
        self.fft.forward(&s.x, &mut s.re, &mut s.im);
        for ((p, &re), &im) in s.power.iter_mut().zip(&s.re).zip(&s.im) {
            *p = re * re + im * im;
        }
        self.bank.project(&s.power, &mut s.mel);
    }
}

/// Per-call working memory of the frame loop (about 9 KB, on the stack).
#[derive(Debug)]
struct Scratch {
    x: [f64; N_FFT],
    re: [f64; N_FREQS],
    im: [f64; N_FREQS],
    power: [f64; N_FREQS],
    mel: [f64; NUM_MEL_BINS],
}

impl Scratch {
    const fn new() -> Self {
        Self {
            x: [0.0; N_FFT],
            re: [0.0; N_FREQS],
            im: [0.0; N_FREQS],
            power: [0.0; N_FREQS],
            mel: [0.0; NUM_MEL_BINS],
        }
    }
}

/// The Slaney filterbank `[201, 128]` of the MLX extractor stored as the sparse matrix it is: every
/// filter is a triangle, i.e. a short contiguous run of non-zero weights.
#[derive(Debug)]
struct SparseMelBank {
    /// First FFT bin of the support of each filter.
    start: [usize; NUM_MEL_BINS],
    /// `weights[offset[m]..offset[m + 1]]` are the weights of filter `m` from bin `start[m]`.
    offset: [usize; NUM_MEL_BINS + 1],
    /// The `f32` weights of the MLX filterbank, widened (not recomputed).
    weights: Vec<f64>,
}

impl SparseMelBank {
    fn new() -> Self {
        let dense = build_slaney_mel_filters(N_FREQS, NUM_MEL_BINS, 0.0, 8000.0, 16000.0);
        let mut start = [0; NUM_MEL_BINS];
        let mut offset = [0; NUM_MEL_BINS + 1];
        let mut weights = Vec::new();
        for m in 0..NUM_MEL_BINS {
            let column = |k: usize| dense[k * NUM_MEL_BINS + m];
            let first = (0..N_FREQS).find(|&k| column(k) != 0.0);
            let last = (0..N_FREQS).rev().find(|&k| column(k) != 0.0);
            if let (Some(first), Some(last)) = (first, last) {
                start[m] = first;
                weights.extend((first..=last).map(|k| f64::from(column(k))));
            }
            offset[m + 1] = weights.len();
        }
        Self {
            start,
            offset,
            weights,
        }
    }

    /// `mel[m] = sum_k power[k] * filter[k][m]`.
    fn project(&self, power: &[f64; N_FREQS], mel: &mut [f64; NUM_MEL_BINS]) {
        for (m, out) in mel.iter_mut().enumerate() {
            let w = &self.weights[self.offset[m]..self.offset[m + 1]];
            let p = &power[self.start[m]..self.start[m] + w.len()];
            *out = w.iter().zip(p).map(|(w, p)| w * p).sum();
        }
    }
}

/// A complex number in `f64` (the FFT has no `f32` intermediate).
#[derive(Clone, Copy, Debug)]
struct Cx {
    re: f64,
    im: f64,
}

impl Cx {
    const ZERO: Self = Self::new(0.0, 0.0);

    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn scale(self, k: f64) -> Self {
        Self::new(self.re * k, self.im * k)
    }

    /// `-i * self`.
    const fn mul_neg_i(self) -> Self {
        Self::new(self.im, -self.re)
    }

    /// `i * self`.
    const fn mul_i(self) -> Self {
        Self::new(-self.im, self.re)
    }
}

impl Add for Cx {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Cx {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Cx {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

/// Real FFT of 400 points in `f64`: the even / odd samples are packed into a 200-point complex
/// signal, transformed as `200 = 8 * 25` (decimation in time, `n = 25 n1 + n2`, `k = k1 + 8 k2`,
/// the 25-point DFT again as `5 * 5`), and split into the 201 one-sided bins.
#[derive(Debug)]
struct RealFft400 {
    /// `exp(-2 pi i n2 k1 / 200)`, `[n2][k1]`: the twiddles between the radix-8 and radix-25
    /// stages.
    tw200: [[Cx; RADIX_A]; RADIX_B],
    /// `exp(-2 pi i b c / 25)`, `[b][c]`: the twiddles between the two radix-5 stages.
    tw25: [[Cx; 5]; 5],
    /// `-i * exp(-2 pi i k / 400) = exp(-2 pi i (k + 100) / 400)`, `k = 0..=100`: the twiddles of
    /// the real-to-complex split.
    tw_split: [Cx; HALF / 2 + 1],
    /// Radix-5 butterfly constants: cosine and sine of `2 pi / 5` (`c1`, `s1`) and `4 pi / 5`
    /// (`c2`, `s2`).
    c1: f64,
    c2: f64,
    s1: f64,
    s2: f64,
}

impl RealFft400 {
    #[allow(clippy::cast_precision_loss)]
    fn new() -> Self {
        // exp(-2 pi i num / den)
        let twiddle = |num: usize, den: usize| {
            let (sin, cos) = (-2.0 * PI * (num as f64) / (den as f64)).sin_cos();
            Cx::new(cos, sin)
        };
        let mut tw200 = [[Cx::ZERO; RADIX_A]; RADIX_B];
        for (n2, row) in tw200.iter_mut().enumerate() {
            for (k1, w) in row.iter_mut().enumerate() {
                *w = twiddle(n2 * k1, HALF);
            }
        }
        let mut tw25 = [[Cx::ZERO; 5]; 5];
        for (b, row) in tw25.iter_mut().enumerate() {
            for (c, w) in row.iter_mut().enumerate() {
                *w = twiddle(b * c, RADIX_B);
            }
        }
        let mut tw_split = [Cx::ZERO; HALF / 2 + 1];
        for (k, w) in tw_split.iter_mut().enumerate() {
            *w = twiddle(k + HALF / 2, N_FFT);
        }
        let (s1, c1) = (2.0 * PI / 5.0).sin_cos();
        let (s2, c2) = (4.0 * PI / 5.0).sin_cos();
        Self {
            tw200,
            tw25,
            tw_split,
            c1,
            c2,
            s1,
            s2,
        }
    }

    /// One-sided spectrum `X[k] = sum_n x[n] exp(-2 pi i n k / 400)`, `k = 0..=200`, of a real
    /// frame.
    fn forward(
        &self,
        frame: &[f64; N_FFT],
        out_re: &mut [f64; N_FREQS],
        out_im: &mut [f64; N_FREQS],
    ) {
        // z[m] = x[2m] + i x[2m + 1] and Z = FFT_200(z). With E / O the spectra of the even / odd
        // samples and W = exp(-2 pi i / 400): X[k] = E[k] + W^k O[k] and X[200 - k] is the
        // conjugate of E[k] - W^k O[k], where E[k] = (Z[k] + conj(Z[200 - k])) / 2 and
        // O[k] = (Z[k] - conj(Z[200 - k])) / 2i.
        let mut packed = [Cx::ZERO; HALF];
        for (z, pair) in packed.iter_mut().zip(frame.as_chunks::<2>().0) {
            *z = Cx::new(pair[0], pair[1]);
        }
        let spectrum = self.fft200(&packed);
        for k in 0..=HALF / 2 {
            let (zk, zmirror) = (spectrum[k], spectrum[(HALF - k) % HALF]);
            let even2 = Cx::new(zk.re + zmirror.re, zk.im - zmirror.im); // 2 E[k]
            let odd2 = Cx::new(zk.re - zmirror.re, zk.im + zmirror.im); // 2i O[k]
            let rotated2 = odd2 * self.tw_split[k]; // 2 W^k O[k]: (1 / i) * W^k is in the table
            let (upper, lower) = ((even2 + rotated2).scale(0.5), (even2 - rotated2).scale(0.5));
            out_re[k] = upper.re;
            out_im[k] = upper.im;
            out_re[HALF - k] = lower.re;
            out_im[HALF - k] = -lower.im;
        }
    }

    /// Forward complex DFT of 200 points.
    fn fft200(&self, z: &[Cx; HALF]) -> [Cx; HALF] {
        // Radix-8 over n1 (stride 25) for every n2, then the twiddle W_200^(n2 k1).
        let mut stage = [[Cx::ZERO; RADIX_B]; RADIX_A];
        for n2 in 0..RADIX_B {
            let column = dft8(std::array::from_fn(|n1| z[n1 * RADIX_B + n2]));
            for (k1, &v) in column.iter().enumerate() {
                stage[k1][n2] = v * self.tw200[n2][k1];
            }
        }
        // 25-point DFT over n2 for every k1: Z[k1 + 8 k2].
        let mut out = [Cx::ZERO; HALF];
        for (k1, row) in stage.iter().enumerate() {
            for (k2, &v) in self.dft25(row).iter().enumerate() {
                out[k1 + RADIX_A * k2] = v;
            }
        }
        out
    }

    /// Forward DFT of 25 points as `5 * 5`: `n = 5 a + b`, `k = c + 5 d`,
    /// `W_25^(n k) = W_5^(a c) W_25^(b c) W_5^(b d)`.
    fn dft25(&self, input: &[Cx; RADIX_B]) -> [Cx; RADIX_B] {
        let mut mid = [[Cx::ZERO; 5]; 5]; // mid[b][c]
        for (b, row) in mid.iter_mut().enumerate() {
            let column = self.dft5(std::array::from_fn(|a| input[5 * a + b]));
            for (c, (slot, &v)) in row.iter_mut().zip(&column).enumerate() {
                *slot = v * self.tw25[b][c];
            }
        }
        let mut out = [Cx::ZERO; RADIX_B];
        for c in 0..5 {
            let row = self.dft5(std::array::from_fn(|b| mid[b][c]));
            for (d, &v) in row.iter().enumerate() {
                out[c + 5 * d] = v;
            }
        }
        out
    }

    /// Forward DFT of 5 points (`y[k] = sum_n x[n] exp(-2 pi i n k / 5)`).
    fn dft5(&self, input: [Cx; 5]) -> [Cx; 5] {
        let [x0, x1, x2, x3, x4] = input;
        let (sum14, diff14) = (x1 + x4, x1 - x4);
        let (sum23, diff23) = (x2 + x3, x2 - x3);
        // Outputs 1 and 4 are `cos14 -+ i sin14`, outputs 2 and 3 are `cos23 -+ i sin23`: the
        // `cos` terms carry the cosines of the roots of unity, the `sin` terms their sines.
        let cos14 = x0 + sum14.scale(self.c1) + sum23.scale(self.c2);
        let cos23 = x0 + sum14.scale(self.c2) + sum23.scale(self.c1);
        let sin14 = diff14.scale(self.s1) + diff23.scale(self.s2);
        let sin23 = diff14.scale(self.s2) - diff23.scale(self.s1);
        [
            x0 + sum14 + sum23,
            cos14 + sin14.mul_neg_i(),
            cos23 + sin23.mul_neg_i(),
            cos23 + sin23.mul_i(),
            cos14 + sin14.mul_i(),
        ]
    }
}

/// Forward DFT of 4 points.
fn dft4(x: [Cx; 4]) -> [Cx; 4] {
    let (t0, t1) = (x[0] + x[2], x[0] - x[2]);
    let (t2, t3) = (x[1] + x[3], x[1] - x[3]);
    [t0 + t2, t1 + t3.mul_neg_i(), t0 - t2, t1 + t3.mul_i()]
}

/// Forward DFT of 8 points (two radix-4 butterflies and the `exp(-2 pi i k / 8)` twiddles).
fn dft8(x: [Cx; 8]) -> [Cx; 8] {
    let e = dft4([x[0], x[2], x[4], x[6]]);
    let o = dft4([x[1], x[3], x[5], x[7]]);
    let h = FRAC_1_SQRT_2;
    let o = [
        o[0],
        Cx::new((o[1].re + o[1].im) * h, (o[1].im - o[1].re) * h), // (1 - i) / sqrt 2
        o[2].mul_neg_i(),
        Cx::new((o[3].im - o[3].re) * h, -(o[3].re + o[3].im) * h), // (-1 - i) / sqrt 2
    ];
    [
        e[0] + o[0],
        e[1] + o[1],
        e[2] + o[2],
        e[3] + o[3],
        e[0] - o[0],
        e[1] - o[1],
        e[2] - o[2],
        e[3] - o[3],
    ]
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
mod tests {
    use std::time::Instant;

    use super::*;

    /// splitmix64: a tiny deterministic generator for the synthetic signals.
    struct Rng(u64);

    impl Rng {
        /// Uniform in `[0, 1)`.
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1_u64 << 53) as f64
        }

        /// Uniform in `[-1, 1)`.
        fn signed(&mut self) -> f64 {
            2.0 * self.unit() - 1.0
        }
    }

    /// A speech-like test signal: a few tones with a slow envelope plus noise.
    fn test_signal(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed);
        (0..n)
            .map(|i| {
                let t = i as f64 / 16_000.0;
                let env = 0.5 + 0.5 * (2.0 * PI * 3.0 * t).sin();
                let tones = 0.20 * (2.0 * PI * 220.0 * t).sin()
                    + 0.12 * (2.0 * PI * 1_330.0 * t).sin()
                    + 0.05 * (2.0 * PI * 5_100.0 * t).sin();
                (env * tones + 0.01 * rng.signed()) as f32
            })
            .collect()
    }

    /// `X[k] = sum_n x[n] exp(-2 pi i n k / N)` for `k = 0..=N/2`, with exactly reduced angles.
    fn direct_dft(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = x.len();
        (0..=n / 2)
            .map(|k| {
                let (mut re, mut im) = (0.0, 0.0);
                for (j, &v) in x.iter().enumerate() {
                    let (s, c) = (-2.0 * PI * ((j * k) % n) as f64 / n as f64).sin_cos();
                    re += v * c;
                    im += v * s;
                }
                (re, im)
            })
            .unzip()
    }

    fn fft_of(x: &[f64; N_FFT]) -> (Vec<f64>, Vec<f64>) {
        let (mut re, mut im) = ([0.0; N_FREQS], [0.0; N_FREQS]);
        tables().fft.forward(x, &mut re, &mut im);
        (re.to_vec(), im.to_vec())
    }

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn the_fft_matches_a_direct_dft_on_random_frames() {
        let mut rng = Rng(11);
        let mut worst = 0.0_f64;
        for _ in 0..16 {
            let x: [f64; N_FFT] = std::array::from_fn(|_| rng.signed());
            let (re, im) = fft_of(&x);
            let (want_re, want_im) = direct_dft(&x);
            worst = worst
                .max(max_abs_diff(&re, &want_re))
                .max(max_abs_diff(&im, &want_im));
        }
        // spectrum values reach ~20; the direct sum itself carries ~1e-14 of rounding
        assert!(worst < 1e-11, "worst |fft - direct dft| = {worst:e}");
    }

    #[test]
    fn the_fft_is_exact_on_impulses_dc_and_nyquist() {
        for n0 in [0, 1, 7, 100, 199, 200, 201, 399] {
            let mut x = [0.0_f64; N_FFT];
            x[n0] = 1.0;
            let (re, im) = fft_of(&x);
            let (want_re, want_im) = direct_dft(&x);
            assert!(max_abs_diff(&re, &want_re) < 1e-13, "impulse at {n0}");
            assert!(max_abs_diff(&im, &want_im) < 1e-13, "impulse at {n0}");
        }
        let (re, im) = fft_of(&[1.0; N_FFT]);
        assert!((re[0] - 400.0).abs() < 1e-12);
        assert!(
            re[1..].iter().chain(&im).all(|v| v.abs() < 1e-12),
            "DC leaks"
        );
        let alternating: [f64; N_FFT] =
            std::array::from_fn(|n| if n % 2 == 0 { 1.0 } else { -1.0 });
        let (re, im) = fft_of(&alternating);
        assert!((re[200] - 400.0).abs() < 1e-12);
        assert!(
            re[..200].iter().chain(&im).all(|v| v.abs() < 1e-12),
            "Nyquist leaks"
        );
    }

    #[test]
    fn the_sparse_filterbank_equals_the_dense_f32_matrix() {
        let t = tables();
        let dense = build_slaney_mel_filters(N_FREQS, NUM_MEL_BINS, 0.0, 8000.0, 16000.0);
        let mut rng = Rng(5);
        let power: [f64; N_FREQS] = std::array::from_fn(|_| 100.0 * rng.unit());
        let mut mel = [0.0_f64; NUM_MEL_BINS];
        t.bank.project(&power, &mut mel);
        for (m, &got) in mel.iter().enumerate() {
            let want: f64 = (0..N_FREQS)
                .map(|k| f64::from(dense[k * NUM_MEL_BINS + m]) * power[k])
                .sum();
            assert!(
                (got - want).abs() <= 1e-12 * want.max(1.0),
                "filter {m}: {got} vs {want}"
            );
            let w = &t.bank.weights[t.bank.offset[m]..t.bank.offset[m + 1]];
            assert!(
                !w.is_empty() && w.iter().all(|&v| v > 0.0),
                "filter {m} is not a triangle"
            );
        }
        // the sparse form is what makes the projection cheap: ~2 non-zero weights per bin
        assert!(
            t.bank.weights.len() < 2 * N_FREQS + NUM_MEL_BINS,
            "{}",
            t.bank.weights.len()
        );
    }

    /// Reflection written the other way round (signed positions folded with `rem_euclid`), i.e. not
    /// through the offset helpers of `mel.rs`.
    fn reflect_reference(pcm: &[f32], pad: usize) -> Vec<f32> {
        let n = pcm.len() as i64;
        let fold = |p: i64| -> usize {
            if n == 1 {
                return 0;
            }
            let period = 2 * (n - 1);
            let m = p.rem_euclid(period);
            (if m < n { m } else { period - m }) as usize
        };
        (-(pad as i64)..n + pad as i64)
            .map(|p| pcm[fold(p)])
            .collect()
    }

    #[test]
    fn reflect_padding_matches_an_independent_construction() {
        let mut rng = Rng(3);
        for n in [1, 2, 3, 5, 100, 199, 200, 201, 399, 400, 401, 1000] {
            let pcm: Vec<f32> = (0..n).map(|_| rng.signed() as f32).collect();
            assert_eq!(reflect_pad(&pcm), reflect_reference(&pcm, PAD), "n = {n}");
        }
    }

    #[test]
    fn empty_input_is_an_empty_spectrogram_with_log10_max_minus_ten() {
        let mel = host_log_mel(&[]);
        assert_eq!(mel.n_mels, 128);
        assert_eq!(mel.n_frames, 0);
        assert_eq!(mel.data, Vec::<f32>::new());
        assert_eq!(mel.log10_max, -10.0);
    }

    #[test]
    fn frame_count_is_max_of_n_over_160_and_one() {
        let pcm = test_signal(24_000, 1);
        for n in [
            1, 2, 100, 159, 160, 161, 319, 320, 321, 399, 400, 401, 479, 480, 481, 1000, 1599,
            1600, 1601, 16_000, 24_000,
        ] {
            let mel = host_log_mel(&pcm[..n]);
            let frames = (n / HOP_LENGTH).max(1);
            assert_eq!(mel.n_frames, frames, "n = {n}");
            assert_eq!(mel.n_mels * mel.n_frames, mel.data.len(), "n = {n}");
            assert_eq!(frame_count(n + 2 * PAD), frames, "n = {n}");
        }
    }

    #[test]
    fn silence_is_the_constant_minus_one_and_a_half() {
        for n in [1, 100, 160, 16_000] {
            let mel = host_log_mel(&vec![0.0; n]);
            assert_eq!(mel.log10_max, -10.0, "n = {n}");
            assert!(mel.data.iter().all(|&v| v == -1.5), "n = {n}");
        }
    }

    #[test]
    fn scaling_the_signal_shifts_every_value_by_the_same_constant() {
        // power scales by 4^k, so log10 shifts by 2 k log10(2) for every bin, and so does the
        // `max - 8` floor: the normalized output shifts by k log10(2) / 2 everywhere, floored
        // values included (the 1e-10 clamp is out of play: the signal is far above it)
        let pcm = test_signal(12_000, 9);
        let base = host_log_mel(&pcm);
        for k in [-2_i32, 1, 3] {
            let scale = 2.0_f32.powi(k);
            let scaled: Vec<f32> = pcm.iter().map(|&v| v * scale).collect();
            let mel = host_log_mel(&scaled);
            let shift = f64::from(k) * 2.0_f64.log10() / 2.0;
            let worst = base
                .data
                .iter()
                .zip(&mel.data)
                .map(|(&a, &b)| (f64::from(b) - f64::from(a) - shift).abs())
                .fold(0.0, f64::max);
            assert!(
                worst < 1e-6,
                "k = {k}: worst deviation from the shift {worst:e}"
            );
            let d = f64::from(mel.log10_max) - f64::from(base.log10_max);
            assert!(
                (d - 4.0 * shift).abs() < 1e-6,
                "k = {k}: log10_max moved by {d}"
            );
        }
    }

    #[test]
    fn output_range_follows_the_floor_rule_and_is_deterministic() {
        let pcm = test_signal(20_000, 4);
        let mel = host_log_mel(&pcm);
        assert_eq!(mel, host_log_mel(&pcm));
        let top = (mel.log10_max + 4.0) / 4.0;
        let bottom = (mel.log10_max - DYNAMIC_RANGE_LOG10 + 4.0) / 4.0;
        assert!(
            mel.data
                .iter()
                .all(|v| v.is_finite() && *v >= bottom && *v <= top)
        );
        assert!(
            mel.data.contains(&top),
            "the loudest bin sits at the top of the range"
        );
        assert!(
            mel.data.contains(&bottom),
            "a speech-like signal reaches the floor"
        );
    }

    #[test]
    fn one_nan_sample_turns_the_whole_output_into_nan_like_mlx() {
        let mut pcm = test_signal(4_000, 2);
        pcm[1_234] = f32::NAN;
        let mel = host_log_mel(&pcm);
        assert_eq!(mel.n_frames, 25);
        assert!(mel.log10_max.is_nan());
        assert!(mel.data.iter().all(|v| v.is_nan()));
    }

    #[test]
    #[ignore = "timing only: cargo test -p chime-voice --release --lib host_mel::tests::timing -- \
                --ignored --nocapture"]
    fn timing_of_one_five_and_fifteen_second_clips() {
        let pcm = test_signal(16_000 * 15, 8);
        let _ = host_log_mel(&pcm[..16_000]); // builds the tables
        for secs in [1, 5, 15] {
            let clip = &pcm[..16_000 * secs];
            let mut times: Vec<_> = (0..25)
                .map(|_| {
                    let t0 = Instant::now();
                    std::hint::black_box(host_log_mel(std::hint::black_box(clip)));
                    t0.elapsed()
                })
                .collect();
            times.sort();
            eprintln!(
                "host_log_mel {secs:>2} s: median {:?}, min {:?}, max {:?}",
                times[12], times[0], times[24]
            );
        }
    }
}
