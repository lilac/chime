//! Helpers shared by the benchmark examples: percentiles, the quiet-machine gate and the step log
//! of the real engine (`#[path]`-included, so everything is `pub` and unused items are allowed).

#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::print_stdout,
    missing_docs
)]

use std::time::Instant;

use chime_candle::device::{DType, Device, Tensor, synchronize};

/// Milliseconds between two instants.
pub fn ms_between(a: Instant, b: Instant) -> f64 {
    b.duration_since(a).as_secs_f64() * 1e3
}

/// Percentile with linear interpolation between order statistics, `sorted` ascending.
pub fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = p / 100.0 * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let f = pos - lo as f64;
    sorted[lo] * (1.0 - f) + sorted[hi] * f
}

/// A sorted copy.
pub fn sorted(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s
}

/// `(p10, p50, p95)` of a series.
pub fn p10_50_95(v: &[f64]) -> (f64, f64, f64) {
    let s = sorted(v);
    (pct(&s, 10.0), pct(&s, 50.0), pct(&s, 95.0))
}

/// The mean of a series.
pub fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// 1 / 5 / 15 minute load averages (`sysctl vm.loadavg`), `[nan; 3]` when unavailable.
pub fn load_avg() -> [f64; 3] {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    let nums: Vec<f64> = out
        .split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .filter_map(|s| s.parse().ok())
        .collect();
    if nums.len() >= 3 {
        [nums[0], nums[1], nums[2]]
    } else {
        [f64::NAN; 3]
    }
}

/// Gate that waits for a quiet moment of the shared machine (the load average does not show GPU
/// contention): 60 tiny GPU round trips must have a p50 within `ratio` of the best seen in this
/// process, and a fixed amount of CPU work must not take more than `ratio` times its best wall
/// time (a descheduled thread shows up as a stretch).
#[derive(Debug)]
pub struct QuietGate {
    pub enabled: bool,
    pub ratio: f64,
    pub max_wait_ms: f64,
    pub best_rt_us: f64,
    pub best_spin_us: f64,
    pub waited_ms: f64,
    pub probes: usize,
    pub timeouts: usize,
}

impl QuietGate {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ratio: 1.5,
            max_wait_ms: 1_000.0,
            best_rt_us: f64::INFINITY,
            best_spin_us: f64::INFINITY,
            waited_ms: 0.0,
            probes: 0,
            timeouts: 0,
        }
    }

    /// `(GPU round trip p50 in us, wall time of the fixed CPU spin in us)`.
    pub fn probe(device: &Device) -> (f64, f64) {
        let x = Tensor::zeros((8, 8), DType::F16, device).unwrap();
        let mut v = Vec::with_capacity(60);
        for _ in 0..60 {
            let t0 = Instant::now();
            let y = x.affine(1.0, 0.0).unwrap();
            synchronize(device).unwrap();
            v.push(t0.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(&y);
        }
        let t0 = Instant::now();
        let mut acc = 0u64;
        for i in 0..400_000u64 {
            acc = acc.wrapping_add(std::hint::black_box(i) ^ (acc >> 3));
        }
        std::hint::black_box(acc);
        let spin = t0.elapsed().as_secs_f64() * 1e6;
        (pct(&sorted(&v), 50.0), spin)
    }

    /// Blocks until the machine looks quiet or `max_wait_ms` passed; returns whether it is quiet.
    pub fn wait(&mut self, device: &Device) -> bool {
        if !self.enabled {
            return true;
        }
        let t0 = Instant::now();
        loop {
            let (rt, spin) = Self::probe(device);
            self.probes += 1;
            self.best_rt_us = self.best_rt_us.min(rt).max(100.0);
            self.best_spin_us = self.best_spin_us.min(spin);
            let quiet =
                rt <= self.ratio * self.best_rt_us && spin <= self.ratio * self.best_spin_us;
            let waited = t0.elapsed().as_secs_f64() * 1e3;
            if quiet || waited > self.max_wait_ms {
                self.waited_ms += waited;
                if !quiet {
                    self.timeouts += 1;
                }
                return quiet;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}

/// One `step` line of the real engine's step log (`step_beams_gather_lps` call).
#[derive(Debug, Clone, Copy)]
pub struct StepSpec {
    pub b: usize,
    pub m: usize,
    pub min_len: usize,
    pub max_len: usize,
    pub hetero: bool,
    pub same_parent: bool,
    pub need_kv: bool,
}

/// A beam search: a maximal run of consecutive `step` lines.
pub type Search = Vec<StepSpec>;

/// Parses the step log of the real engine (`bench/results/determinism_real_engine/*.steplog`).
pub fn parse_step_log(text: &str) -> Vec<Search> {
    let mut searches: Vec<Search> = Vec::new();
    let mut cur: Search = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("step ") else {
            if !cur.is_empty() {
                searches.push(std::mem::take(&mut cur));
            }
            continue;
        };
        let field = |key: &str| -> Option<&str> {
            rest.split_whitespace()
                .find_map(|kv| kv.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
        };
        let num = |key: &str| field(key).and_then(|v| v.parse::<usize>().ok());
        let flag = |key: &str| field(key).is_some_and(|v| v == "true");
        if let (Some(b), Some(m), Some(min_len), Some(max_len)) =
            (num("b"), num("m"), num("min_len"), num("max_len"))
        {
            cur.push(StepSpec {
                b,
                m,
                min_len,
                max_len,
                hetero: flag("hetero"),
                same_parent: flag("same_parent"),
                need_kv: flag("need_kv"),
            });
        }
    }
    if !cur.is_empty() {
        searches.push(cur);
    }
    searches
}

/// `--name a,b,c` (or `--name value`) from the arguments.
pub fn list_arg(name: &str) -> Option<Vec<String>> {
    let args: Vec<String> = std::env::args().collect();
    let at = args.iter().position(|a| a == name)?;
    Some(args.get(at + 1)?.split(',').map(str::to_string).collect())
}

/// `--name` is present.
pub fn flag_arg(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

/// A small deterministic generator (xorshift64*), for reproducible parent choices.
#[derive(Debug, Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}
