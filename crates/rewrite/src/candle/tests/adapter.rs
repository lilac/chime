//! The low-rank adapter of the rewrite layer (`layer::Adapter`) against `f64` host arithmetic, for
//! the shapes of Qwen3-1.7B: the projection to the rank is a matrix-vector product for one row, a
//! batched split-`K` product for a prefill of inputs that split (2048 and 6144 wide), and a plain
//! product otherwise; `q` and `v` merge into one adapter whose `B` has zeros where `k` is.

use chime_candle::{device::DType, lora::LoraOverlay};

use super::{Rng, host, tiny_devices};
use crate::candle::layer::Adapter;

const RANK: usize = 16;

fn overlay(rng: &mut Rng, n_in: usize, n_out: usize) -> (LoraOverlay, Vec<f32>, Vec<f32>) {
    let a = rng.vec(RANK * n_in, 1.0 / (n_in as f32).sqrt());
    let b = rng.vec(n_out * RANK, 0.5);
    let t = |v: &[f32], r, c| {
        chime_candle::device::Tensor::from_vec(
            v.to_vec(),
            (r, c),
            &chime_candle::device::Device::Cpu,
        )
        .unwrap()
    };
    let o = LoraOverlay::from_raw(&t(&a, RANK, n_in), &t(&b, n_out, RANK), DType::F32).unwrap();
    (o, a, b)
}

/// `y[r, col + j] += sum_i (sum_k x[r, k] a[i, k]) b[j, i]`.
fn add_reference(
    y: &mut [f64],
    x: &[f32],
    rows: usize,
    n_in: usize,
    (a, b): (&[f32], &[f32]),
    at: (usize, usize, usize),
) {
    let (col, width, out) = at;
    for r in 0..rows {
        let low: Vec<f64> = (0..RANK)
            .map(|i| {
                (0..n_in)
                    .map(|k| f64::from(x[r * n_in + k]) * f64::from(a[i * n_in + k]))
                    .sum()
            })
            .collect();
        for j in 0..width {
            y[r * out + col + j] += (0..RANK)
                .map(|i| low[i] * f64::from(b[j * RANK + i]))
                .sum::<f64>();
        }
    }
}

#[test]
fn adapters_match_f64_arithmetic_for_one_row_and_for_a_prefill() {
    let mut rng = Rng::new(21);
    let (q_dim, kv_dim) = (2048usize, 1024usize);
    let width = q_dim + 2 * kv_dim;
    for n_in in [2048usize, 6144, 128] {
        let (q, qa, qb) = overlay(&mut rng, n_in, q_dim);
        let (v, va, vb) = overlay(&mut rng, n_in, kv_dim);
        for device in tiny_devices() {
            // the merged q/v adapter of the fused QKV output, and a single adapter
            let merged = Adapter::new(&[(&q, 0), (&v, q_dim + kv_dim)], width, &device).unwrap();
            let single = Adapter::new(&[(&q, 0)], q_dim, &device).unwrap();
            for rows in [1usize, 5, 118] {
                let x = rng.vec(rows * n_in, 1.0);
                let xt =
                    chime_candle::device::Tensor::from_vec(x.clone(), (1, rows, n_in), &device)
                        .unwrap();

                let mut want = vec![0.0f64; rows * width];
                add_reference(&mut want, &x, rows, n_in, (&qa, &qb), (0, q_dim, width));
                add_reference(
                    &mut want,
                    &x,
                    rows,
                    n_in,
                    (&va, &vb),
                    (q_dim + kv_dim, kv_dim, width),
                );
                let got = host(&merged.delta(&xt).unwrap());
                assert_eq!(got.len(), want.len());
                let tol = 2e-4 * (n_in as f64 / 2048.0).max(1.0);
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (f64::from(*g) - w).abs() <= tol * (1.0 + w.abs()),
                        "merged q/v, in {n_in}, {rows} rows, {} [{i}]: {g} vs {w}",
                        crate::candle::tests::device_name(&device)
                    );
                }
                // columns of k are exactly zero
                for r in 0..rows {
                    assert!(
                        got[r * width + q_dim..r * width + q_dim + kv_dim]
                            .iter()
                            .all(|&g| g == 0.0)
                    );
                }

                let mut want = vec![0.0f64; rows * q_dim];
                add_reference(&mut want, &x, rows, n_in, (&qa, &qb), (0, q_dim, q_dim));
                let got = host(&single.delta(&xt).unwrap());
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (f64::from(*g) - w).abs() <= tol * (1.0 + w.abs()),
                        "single, in {n_in}, {rows} rows [{i}]: {g} vs {w}"
                    );
                }
            }
        }
    }
}
