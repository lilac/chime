//! The `--record` ledger of `chime bench` (`benchmarks/history.jsonl`): one JSON object per line.
//!
//! A row names the engine that produced it, except for MLX: every row already in the ledger is an
//! MLX row, and the default build keeps writing exactly the bytes it always wrote. Any other engine
//! ends its rows with a `"backend"` field, so a candle run can never be mistaken for the MLX row of
//! the same version and tag. A reader treats a row without the field as an MLX row.

use chime_nn::BackendKind;

/// The labels and scores of one finished `chime bench` run: one line of the ledger.
#[derive(Debug)]
pub struct LedgerRow<'a> {
    /// Unix time of the run, in seconds.
    pub timestamp: u64,
    /// Version of the binary that ran the suite.
    pub version: &'a str,
    /// Run tag (`--tag`), e.g. `v0.27.0-route-a-dev`.
    pub tag: &'a str,
    /// File name of the benchmark suite.
    pub suite: &'a str,
    /// Number of benchmark cases that ran.
    pub cases: usize,
    /// Top-1 accuracy in percent.
    pub acc_at_1: f64,
    /// Top-3 hit rate in percent.
    pub hit_at_3: f64,
    /// Top-5 hit rate in percent.
    pub hit_at_5: f64,
    /// Mean reciprocal rank.
    pub mrr: f64,
    /// Median per-case latency in microseconds.
    pub p50_us: u64,
    /// 95th percentile per-case latency in microseconds.
    pub p95_us: u64,
    /// 99th percentile per-case latency in microseconds.
    pub p99_us: u64,
    /// The engine that produced the run.
    pub backend: BackendKind,
}

impl LedgerRow<'_> {
    /// The row as one JSON line, without the trailing newline.
    pub fn to_line(&self) -> String {
        let mut fields = vec![
            ("timestamp", self.timestamp.to_string()),
            ("version", format!("{:?}", self.version)),
            ("tag", format!("{:?}", self.tag)),
            ("suite", format!("{:?}", self.suite)),
            ("cases", self.cases.to_string()),
            ("acc_at_1", format!("{:.2}", self.acc_at_1)),
            ("hit_at_3", format!("{:.2}", self.hit_at_3)),
            ("hit_at_5", format!("{:.2}", self.hit_at_5)),
            ("mrr", format!("{:.4}", self.mrr)),
            ("p50_us", self.p50_us.to_string()),
            ("p95_us", self.p95_us.to_string()),
            ("p99_us", self.p99_us.to_string()),
        ];
        if self.backend != BackendKind::Mlx {
            fields.push(("backend", format!("{:?}", self.backend.as_str())));
        }
        let body: Vec<String> = fields
            .iter()
            .map(|(key, value)| format!("\"{key}\":{value}"))
            .collect();
        format!("{{{}}}", body.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of `benchmarks/history.jsonl` as the pristine MLX build wrote it (v0.17.0, dev suite).
    const LEDGER_ROW_MLX: &str = concat!(
        "{\"timestamp\":1795918781,\"version\":\"0.17.0\",\"tag\":\"v0.17.0-route-a-dev\",",
        "\"suite\":\"dev_suite.tsv\",\"cases\":1258,\"acc_at_1\":95.31,\"hit_at_3\":99.05,",
        "\"hit_at_5\":99.05,\"mrr\":0.9707,\"p50_us\":55319,\"p95_us\":199560,\"p99_us\":334858}"
    );

    fn row(backend: BackendKind) -> LedgerRow<'static> {
        LedgerRow {
            timestamp: 1_795_918_781,
            version: "0.17.0",
            tag: "v0.17.0-route-a-dev",
            suite: "dev_suite.tsv",
            cases: 1258,
            acc_at_1: 95.31,
            hit_at_3: 99.05,
            hit_at_5: 99.05,
            mrr: 0.9707,
            p50_us: 55_319,
            p95_us: 199_560,
            p99_us: 334_858,
            backend,
        }
    }

    #[test]
    fn an_mlx_row_is_byte_identical_to_the_rows_already_in_the_ledger() {
        assert_eq!(row(BackendKind::Mlx).to_line(), LEDGER_ROW_MLX);
    }

    #[test]
    fn every_other_engine_ends_its_row_with_its_name() {
        let head = LEDGER_ROW_MLX.strip_suffix('}').unwrap_or_default();
        for kind in [BackendKind::Candle, BackendKind::Reference] {
            assert_eq!(
                row(kind).to_line(),
                format!("{head},\"backend\":\"{}\"}}", kind.as_str()),
                "{kind}"
            );
        }
    }

    #[test]
    fn the_rows_of_two_engines_never_compare_equal() {
        let lines: Vec<String> = [
            BackendKind::Mlx,
            BackendKind::Candle,
            BackendKind::Reference,
        ]
        .into_iter()
        .map(|kind| row(kind).to_line())
        .collect();
        for (i, a) in lines.iter().enumerate() {
            for b in &lines[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}
