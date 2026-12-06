//! `CHIME_CANDLE_CPU_ATTENTION` forces the route of the attention on the CPU.
//!
//! The variable is read once per process, so the test runs itself as a child for every setting
//! (the same technique as the thread-count tests of the fork): `composed` sends every problem to
//! the composed code, `fused` to the fork's kernel, and without it the rule decides by the number
//! of queries and the platform (`attn::cpu_composed_from`). A route is recognised by its bits:
//! `sdpa` is bit-equal to `sdpa_composed` exactly when it ran the composed code.

#![allow(
    missing_docs,
    clippy::cast_precision_loss,
    clippy::print_stdout,
    clippy::unwrap_used
)]

use std::process::Command;

use chime_candle::{
    attn::{Mask, Matmul, cpu_composed_from, sdpa, sdpa_composed},
    device::{DType, Device, Tensor},
};

const CHILD: &str = "CHIME_ATTN_ROUTE_CHILD";

/// A deterministic tensor (xorshift), whatever the machine.
fn noise(dims: &[usize], seed: u64) -> Tensor {
    let n: usize = dims.iter().product();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let v: Vec<f32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        })
        .collect();
    Tensor::from_vec(v, dims.to_vec(), &Device::Cpu).unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// The child: prints, for a few numbers of queries, whether `sdpa` ran the composed code.
#[test]
fn child_prints_the_routes() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    for q_len in [8usize, 600] {
        let (q, k, v) = (
            noise(&[1, 4, q_len, 64], 1),
            noise(&[1, 2, q_len, 64], 2),
            noise(&[1, 2, q_len, 64], 3),
        );
        assert_eq!(q.dtype(), DType::F32);
        let routed = sdpa(&q, &k, &v, 0.125, Mask::None).unwrap();
        let composed = sdpa_composed(&q, &k, &v, 0.125, Mask::None).unwrap();
        println!(
            "ROUTE {q_len} composed={}",
            bits(&routed) == bits(&composed)
        );
    }
}

/// The routes of a child with `setting` as `CHIME_CANDLE_CPU_ATTENTION` (`None`: not set).
fn routes(setting: Option<&str>) -> Vec<(usize, bool)> {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "child_prints_the_routes",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD, "1");
    match setting {
        Some(v) => cmd.env("CHIME_CANDLE_CPU_ATTENTION", v),
        None => cmd.env_remove("CHIME_CANDLE_CPU_ATTENTION"),
    };
    let out = cmd.output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{setting:?}: {text}");
    text.lines()
        .filter_map(|l| l.split_once("ROUTE "))
        .map(|(_, rest)| {
            let (q, c) = rest.split_once(" composed=").unwrap();
            (q.parse().unwrap(), c.trim() == "true")
        })
        .collect()
}

#[test]
fn the_environment_forces_the_route() {
    assert_eq!(routes(Some("composed")), [(8, true), (600, true)]);
    assert_eq!(routes(Some("Composed ")), [(8, true), (600, true)]);
    assert_eq!(routes(Some("fused")), [(8, false), (600, false)]);
    // any other value, and no value: by the number of queries (8 is below every threshold, 600
    // above)
    let by_rule = cpu_composed_from(Matmul::current()).is_some_and(|f| 600 >= f);
    for setting in [None, Some("auto"), Some(""), Some("nonsense")] {
        assert_eq!(routes(setting), [(8, false), (600, by_rule)], "{setting:?}");
    }
}
