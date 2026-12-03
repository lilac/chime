//! ORACLE-TREE ONLY. Latency baseline of the REAL Rust-MLX model API (the L3 reference of the
//! candle port).
//!
//! Every number is the wall time of ONE product API call on the main thread, including the GPU sync
//! the product performs (`eval` inside the call) and the host read-back (`as_slice().to_vec()`),
//! measured with `Instant` around the call:
//!   * `ensure_prefix_cached_with_scales`  cold prefill of N tokens / incremental +1 token
//!   * `step_beams_gather_lps`             B beams x KV length x allowed-id count M (SNLM head),
//!     with child KV
//!   * `step_beams_gather_lps_no_kv`       the closure variant (M = 4 punctuation ids), no child KV
//!   * `score_candidates_with_closure` / `score_candidates_joint_lps_with_scales`
//! With `--features split` (chime-neural/oracle-timing) each call is additionally split into
//! graph build | encode+submit (async_eval) | GPU wait (eval) | post (read-back, child-KV slicing
//! is inside `build`).
//!
//!   oracle-bench --out FILE.json [--iters 300] [--warmup 40] [--only
//! prefix,step,msweep,nokv,score,lora]                [--b 1,2,4,8,12,18] [--kv 4,8,16,64,128,256]
//! [--m-main 32] [--m 2,8,32,128,512] [--prefix 2,8,24,48,96]                [--tag T]

use std::{collections::BTreeMap, fs, path::PathBuf, process::Command, time::Instant};

use anyhow::{Context, Result, anyhow, bail};
use chime_neural::{
    CompactVocab, LoraMountSpec, LoraRouting, MlxBeamKv, MlxPrefixCache, MlxTransformer,
    ModelConfig,
};
use serde_json::{Value, json};

const MODEL_DIR: &str = "/Users/USER/chime-port/models/base/neural";
const CLASSICS: &str =
    "/Users/USER/chime-port/models/pack-classics/classics-poetry.imepack/lora.safetensors";
const TECH: &str =
    "/Users/USER/chime-port/models/pack-tech/tech-developer.imepack/lora.safetensors";
const CLOSURE_WEIGHT: f32 = 1.05;

const TEXT: &str =
    "。昨天下午我和同事在会议室里讨论了新产品的设计方案，大家都觉得这个方案非常有道理，\
     但是预算还需要进一步确认。会议结束以后，我们一起去楼下的咖啡馆喝了一杯咖啡，\
     聊了聊最近的工作安排和周末的计划。我在用macOS开发Rust项目，\
     每次提交代码之前都会运行单元测试和代码格式化工具，确保持续集成流水线能够顺利通过。\
     如果测试失败了，就需要先查看日志，再定位具体的问题。国家统计局今天发布的数据显示，\
     上半年国内生产总值同比增长百分之五点三，其中第三产业增加值增长较快，消费市场持续恢复，\
     进出口总额也保持了稳定增长的态势。她推开窗户，看见远处的山顶还覆盖着一层薄薄的积雪。\
     你起得真早，他笑着说，我还以为你昨晚没有睡好呢。她摇了摇头，没有回答，只是静静地望着窗外。\
     床前明月光，疑是地上霜。举头望明月，低头思故乡。春眠不觉晓，处处闻啼鸟。夜来风雨声，\
     花落知多少。你明天下午有空吗？我想请你一起去看电影，看完电影我们可以去吃火锅。今天天气很好，\
     我们一起去公园散步吧。他戴着一副眼镜，她有一双美丽的眼睛，我在图书馆借了一本书，\
     公园里有一棵大树，请把这份文件发送到我的邮箱，代码已经提交到仓库，\
     明天的会议安排在下午三点请大家准时参加。";

#[derive(Default)]
struct Series {
    total: Vec<f64>,
    build: Vec<f64>,
    encode: Vec<f64>,
    wait: Vec<f64>,
    post: Vec<f64>,
    /// `--ab` (split build only): totals of the iterations that ran the product's plain `eval`
    /// path
    plain: Vec<f64>,
}

fn us(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let r = p / 100.0 * (sorted.len() - 1) as f64;
    let (lo, hi) = (r.floor() as usize, r.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (r - lo as f64)
}

/// Linear-interpolated percentiles (numpy default), mean, min, max, population std.
fn summ(v: &[f64]) -> Value {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len() as f64;
    let mean = s.iter().sum::<f64>() / n;
    let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    json!({
        "p50": pct(&s, 50.0), "p95": pct(&s, 95.0), "p99": pct(&s, 99.0), "mean": mean,
        "min": s.first().copied().unwrap_or(f64::NAN), "max": s.last().copied().unwrap_or(f64::NAN), "std": var.sqrt(),
    })
}

/// Runs `f` `warmup + iters` times; each call's wall time is taken around the call only (outputs
/// are dropped after the timer stops, like the product drops old parents between steps). With `ab`
/// (split build) the calls alternate between the product's plain `eval` path and the split path
/// (`async_eval; eval` + stamps), so both are measured under the same machine conditions: `iters`
/// timed calls of EACH kind.
fn run_timed<T>(
    warmup: usize,
    iters: usize,
    ab: bool,
    mut f: impl FnMut() -> Result<T>,
) -> Result<Series> {
    let mut s = Series::default();
    let total_calls = if ab {
        2 * (warmup + iters)
    } else {
        warmup + iters
    };
    for i in 0..total_calls {
        let (split_mode, timed) = if ab {
            (i % 2 == 0, i / 2 >= warmup)
        } else {
            (true, i >= warmup)
        };
        #[cfg(feature = "split")]
        {
            chime_neural::mlx_backend::oracle_timing::set_enabled(split_mode);
            let _ = chime_neural::mlx_backend::oracle_timing::take();
        }
        let t0 = Instant::now();
        let out = f()?;
        let t1 = Instant::now();
        std::hint::black_box(&out);
        drop(out);
        if timed {
            if split_mode {
                s.total.push(us(t1 - t0));
                #[cfg(feature = "split")]
                if let Some(st) = chime_neural::mlx_backend::oracle_timing::take() {
                    s.build.push(us(st.pre_eval - t0));
                    s.encode.push(us(st.submitted - st.pre_eval));
                    s.wait.push(us(st.done - st.submitted));
                    s.post.push(us(t1 - st.done));
                }
            } else {
                s.plain.push(us(t1 - t0));
            }
        }
        #[cfg(not(feature = "split"))]
        let _ = split_mode;
    }
    #[cfg(feature = "split")]
    chime_neural::mlx_backend::oracle_timing::set_enabled(true);
    Ok(s)
}

fn entry(api: &str, variant: &str, params: Value, s: &Series) -> Value {
    let mut v = json!({
        "api": api, "variant": variant, "params": params, "n": s.total.len(),
        "total_us": summ(&s.total),
        "samples_us": {"total": s.total},
    });
    if !s.build.is_empty() {
        v["split_us"] = json!({
            "build": summ(&s.build), "encode_submit": summ(&s.encode),
            "gpu_wait": summ(&s.wait), "post": summ(&s.post),
        });
        v["samples_us"]["build"] = json!(s.build);
        v["samples_us"]["encode_submit"] = json!(s.encode);
        v["samples_us"]["gpu_wait"] = json!(s.wait);
        v["samples_us"]["post"] = json!(s.post);
    }
    if !s.plain.is_empty() {
        v["ab"] =
            json!({"plain_eval_total_us": summ(&s.plain), "split_path_total_us": summ(&s.total)});
        v["samples_us"]["plain_eval_total"] = json!(s.plain);
    }
    let t = &v["total_us"];
    eprintln!(
        "  {api:30} {variant:12} {params:62} p50 {:9.1} p95 {:9.1} mean {:9.1} us{}",
        t["p50"].as_f64().unwrap_or(0.0),
        t["p95"].as_f64().unwrap_or(0.0),
        t["mean"].as_f64().unwrap_or(0.0),
        if s.build.is_empty() {
            String::new()
        } else if !s.plain.is_empty() {
            format!(
                "  | plain-eval p50 {:8.1} | build {:7.1} enc {:7.1} wait {:8.1} post {:6.1}",
                v["ab"]["plain_eval_total_us"]["p50"]
                    .as_f64()
                    .unwrap_or(0.0),
                v["split_us"]["build"]["p50"].as_f64().unwrap_or(0.0),
                v["split_us"]["encode_submit"]["p50"]
                    .as_f64()
                    .unwrap_or(0.0),
                v["split_us"]["gpu_wait"]["p50"].as_f64().unwrap_or(0.0),
                v["split_us"]["post"]["p50"].as_f64().unwrap_or(0.0)
            )
        } else {
            format!(
                "  | build {:7.1} enc {:7.1} wait {:8.1} post {:6.1}",
                v["split_us"]["build"]["p50"].as_f64().unwrap_or(0.0),
                v["split_us"]["encode_submit"]["p50"]
                    .as_f64()
                    .unwrap_or(0.0),
                v["split_us"]["gpu_wait"]["p50"].as_f64().unwrap_or(0.0),
                v["split_us"]["post"]["p50"].as_f64().unwrap_or(0.0)
            )
        },
        params = params.to_string()
    );
    v
}

fn load_avg() -> String {
    Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

fn parse_list(s: &str) -> Result<Vec<usize>> {
    s.split(',')
        .filter(|x| !x.is_empty())
        .map(|x| {
            x.parse::<usize>()
                .with_context(|| format!("bad number {x}"))
        })
        .collect()
}

struct Ctx {
    model: MlxTransformer,
    toks: Vec<u32>,
    closure_ids: Vec<u32>,
    warmup: usize,
    iters: usize,
    ab: bool,
}

impl Ctx {
    /// A real root KV exactly as the product makes it: `ensure_prefix_cached_with_scales` then
    /// `to_beam_kv`.
    fn parent(&self, len: usize, scales: &[f32]) -> Result<MlxBeamKv> {
        let mut c = MlxPrefixCache::new();
        self.model
            .ensure_prefix_cached_with_scales(&self.toks[..len], scales, &mut c)
            .map_err(|e| anyhow!("{e}"))?;
        Ok(c.to_beam_kv())
    }

    /// Deterministic sorted+deduped allowed-id set of exactly `m` ids spread over the CJK part of
    /// the vocab.
    fn allowed(m: usize) -> Vec<u32> {
        let mut v: Vec<u32> = (0..m)
            .map(|i| 3 + ((i * 7919 + 11) % 36000) as u32)
            .collect();
        v.sort_unstable();
        v.dedup();
        assert_eq!(v.len(), m);
        v
    }

    fn step_tokens(&self, b: usize) -> Vec<u32> {
        (0..b)
            .map(|i| self.toks[(i * 7 + 3) % self.toks.len()])
            .collect()
    }
}

fn bench_prefix(c: &Ctx, ns: &[usize], out: &mut Vec<Value>) -> Result<()> {
    eprintln!("== ensure_prefix_cached_with_scales");
    for &n in ns {
        let toks = &c.toks[..n];
        let s = run_timed(c.warmup, c.iters, c.ab, || {
            let mut cache = MlxPrefixCache::new();
            c.model
                .ensure_prefix_cached_with_scales(toks, &[], &mut cache)
                .map_err(|e| anyhow!("{e}"))?;
            Ok(cache)
        })?;
        out.push(entry(
            "ensure_prefix_cached_with_scales",
            "cold",
            json!({"tokens": n, "delta": n}),
            &s,
        ));
        let mut base = MlxPrefixCache::new();
        c.model
            .ensure_prefix_cached_with_scales(&c.toks[..n], &[], &mut base)
            .map_err(|e| anyhow!("{e}"))?;
        let toks1 = &c.toks[..n + 1];
        let s = run_timed(c.warmup, c.iters, c.ab, || {
            let mut cache = base.clone(); // handle clone: the cached arrays are never mutated in place
            c.model
                .ensure_prefix_cached_with_scales(toks1, &[], &mut cache)
                .map_err(|e| anyhow!("{e}"))?;
            Ok(cache)
        })?;
        out.push(entry(
            "ensure_prefix_cached_with_scales",
            "incr+1",
            json!({"tokens": n + 1, "cached": n, "delta": 1}),
            &s,
        ));
    }
    Ok(())
}

/// Parent lengths of the B beams for a path variant (the product's beams: 52% equal-length distinct
/// objects `concat`, 37% `hetero` with a spread of 1-2 tokens, 8.5% one shared parent, 2.7% a
/// single beam; see README).
fn parent_lens(path: &str, b: usize, l: usize) -> Vec<usize> {
    match path {
        "hetero" => (0..b).map(|i| l - (i % 3)).collect(), // L, L-1, L-2, L, ...
        _ => vec![l; b],
    }
}

fn bench_step(c: &Ctx, bs: &[usize], kvs: &[usize], m: usize, out: &mut Vec<Value>) -> Result<()> {
    eprintln!(
        "== step_beams_gather_lps, M={m}: single / concat (equal lengths) / hetero (spread 2) / \
         same_parent"
    );
    let allowed = Ctx::allowed(m);
    for &l in kvs {
        for &b in bs {
            let toks = c.step_tokens(b);
            let paths: &[&str] = if b == 1 {
                &["single"]
            } else {
                &["concat", "hetero", "same_parent"]
            };
            for &path in paths {
                let s = if path == "same_parent" {
                    let root = c.parent(l, &[])?;
                    let refs: Vec<&MlxBeamKv> = vec![&root; b];
                    run_timed(c.warmup, c.iters, c.ab, || {
                        c.model
                            .step_beams_gather_lps(&refs, &toks, &allowed, &[])
                            .map_err(|e| anyhow!("{e}"))
                    })?
                } else {
                    // distinct real parent objects, one prefill per beam (as the product's per-beam
                    // KV)
                    let parents: Vec<MlxBeamKv> = parent_lens(path, b, l)
                        .into_iter()
                        .map(|len| c.parent(len, &[]))
                        .collect::<Result<_>>()?;
                    let refs: Vec<&MlxBeamKv> = parents.iter().collect();
                    run_timed(c.warmup, c.iters, c.ab, || {
                        c.model
                            .step_beams_gather_lps(&refs, &toks, &allowed, &[])
                            .map_err(|e| anyhow!("{e}"))
                    })?
                };
                out.push(entry(
                    "step_beams_gather_lps",
                    path,
                    json!({"B": b, "kv_len": l, "M": m}),
                    &s,
                ));
            }
        }
    }
    Ok(())
}

fn bench_m_sweep(c: &Ctx, ms: &[usize], out: &mut Vec<Value>) -> Result<()> {
    eprintln!("== step_beams_gather_lps M sweep (concat path; B in {{1, 8}}, KV in {{8, 64}})");
    for (b, l) in [(1usize, 8usize), (1, 64), (8, 8), (8, 64)] {
        let parents: Vec<MlxBeamKv> = (0..b).map(|_| c.parent(l, &[])).collect::<Result<_>>()?;
        let refs: Vec<&MlxBeamKv> = parents.iter().collect();
        let toks = c.step_tokens(b);
        for &m in ms {
            let allowed = Ctx::allowed(m);
            let s = run_timed(c.warmup, c.iters, c.ab, || {
                c.model
                    .step_beams_gather_lps(&refs, &toks, &allowed, &[])
                    .map_err(|e| anyhow!("{e}"))
            })?;
            out.push(entry(
                "step_beams_gather_lps",
                if b == 1 { "single" } else { "concat" },
                json!({"B": b, "kv_len": l, "M": m, "sweep": "M"}),
                &s,
            ));
        }
    }
    Ok(())
}

fn bench_nokv(c: &Ctx, bs: &[usize], kvs: &[usize], out: &mut Vec<Value>) -> Result<()> {
    eprintln!(
        "== step_beams_gather_lps_no_kv (closure ids, M = {}; hetero spread <= 2)",
        c.closure_ids.len()
    );
    for &l in kvs {
        for &b in bs {
            let parents: Vec<MlxBeamKv> = parent_lens("hetero", b, l)
                .into_iter()
                .map(|len| c.parent(len, &[]))
                .collect::<Result<_>>()?;
            let refs: Vec<&MlxBeamKv> = parents.iter().collect();
            let toks = c.step_tokens(b);
            let s = run_timed(c.warmup, c.iters, c.ab, || {
                c.model
                    .step_beams_gather_lps_no_kv(&refs, &toks, &c.closure_ids, &[])
                    .map_err(|e| anyhow!("{e}"))
            })?;
            out.push(entry(
                "step_beams_gather_lps_no_kv",
                if b == 1 { "single" } else { "hetero" },
                json!({"B": b, "kv_len": l, "M": c.closure_ids.len()}),
                &s,
            ));
        }
    }
    Ok(())
}

fn bench_score(c: &Ctx, out: &mut Vec<Value>) -> Result<()> {
    eprintln!("== score_candidates_* (batched [B_cand, L_max] pass over the broadcast prefix KV)");
    for n in [2usize, 24, 48] {
        let mut cache = MlxPrefixCache::new();
        c.model
            .ensure_prefix_cached_with_scales(&c.toks[..n], &[], &mut cache)
            .map_err(|e| anyhow!("{e}"))?;
        for n_cands in [2usize, 4, 8, 16] {
            for cand_len in [3usize, 6, 9] {
                // candidate token strings of length cand_len (the product scores whole-sentence
                // proposals: median 6 tokens)
                let cands: Vec<Vec<u32>> = (0..n_cands)
                    .map(|i| {
                        (0..cand_len)
                            .map(|j| c.toks[(60 + i * 5 + j * 3) % c.toks.len()])
                            .collect()
                    })
                    .collect();
                let s = run_timed(c.warmup, c.iters, c.ab, || {
                    c.model
                        .score_candidates_with_closure(
                            &cache,
                            &cands,
                            &[],
                            &c.closure_ids,
                            CLOSURE_WEIGHT,
                        )
                        .map_err(|e| anyhow!("{e}"))
                })?;
                out.push(entry(
                    "score_candidates_with_closure",
                    "closure",
                    json!({"prefix_tokens": n, "cands": n_cands, "cand_len": cand_len}),
                    &s,
                ));
                if n_cands == 8 {
                    let s = run_timed(c.warmup, c.iters, c.ab, || {
                        c.model
                            .score_candidates_joint_lps_with_scales(&cache, &cands, &[])
                            .map_err(|e| anyhow!("{e}"))
                    })?;
                    out.push(entry(
                        "score_candidates_joint_lps",
                        "no_closure",
                        json!({"prefix_tokens": n, "cands": n_cands, "cand_len": cand_len}),
                        &s,
                    ));
                }
            }
        }
    }
    Ok(())
}

fn bench_lora(c: &Ctx, cfg: &ModelConfig, m: usize, out: &mut Vec<Value>) -> Result<()> {
    eprintln!("== with both LoRA cartridges mounted (rank 8 x 2, scales [0.45, 0.45])");
    let mut lm = MlxTransformer::load_safetensors_file(
        cfg,
        &PathBuf::from(MODEL_DIR).join("model.safetensors"),
    )
    .map_err(|e| anyhow!("{e}"))?;
    for (id, path, routing) in [
        ("classics-poetry", CLASSICS, LoraRouting::Classical),
        ("tech-developer", TECH, LoraRouting::Developer),
    ] {
        lm.mount_lora_safetensors(&LoraMountSpec {
            id: id.into(),
            path: PathBuf::from(path),
            scale: 1.0,
            routing,
        })
        .map_err(|e| anyhow!("{e}"))?;
    }
    let scales = [0.45_f32, 0.45];
    let n = 24;
    let toks = &c.toks[..n];
    let s = run_timed(c.warmup, c.iters, c.ab, || {
        let mut cache = MlxPrefixCache::new();
        lm.ensure_prefix_cached_with_scales(toks, &scales, &mut cache)
            .map_err(|e| anyhow!("{e}"))?;
        Ok(cache)
    })?;
    out.push(entry(
        "ensure_prefix_cached_with_scales",
        "cold+lora2",
        json!({"tokens": n, "delta": n}),
        &s,
    ));
    let allowed = Ctx::allowed(m);
    for (b, l) in [(1usize, 64usize), (8, 64)] {
        let mut ps = Vec::new();
        for i in 0..b {
            let mut cache = MlxPrefixCache::new();
            lm.ensure_prefix_cached_with_scales(&c.toks[..l - (i % 4)], &scales, &mut cache)
                .map_err(|e| anyhow!("{e}"))?;
            ps.push(cache.to_beam_kv());
        }
        let refs: Vec<&MlxBeamKv> = ps.iter().collect();
        let tk = c.step_tokens(b);
        let s = run_timed(c.warmup, c.iters, c.ab, || {
            lm.step_beams_gather_lps(&refs, &tk, &allowed, &scales)
                .map_err(|e| anyhow!("{e}"))
        })?;
        out.push(entry(
            "step_beams_gather_lps",
            "lora2",
            json!({"B": b, "kv_len": l, "M": m}),
            &s,
        ));
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut out_path: Option<PathBuf> = None;
    let mut iters = 300usize;
    let mut warmup = 40usize;
    let mut only: Vec<String> = Vec::new();
    let mut bs = vec![1usize, 2, 4, 8, 12, 18];
    let mut kvs = vec![4usize, 8, 16, 64, 128, 256];
    let mut m_main = 32usize;
    let mut ms = vec![2usize, 8, 32, 128, 512];
    let mut prefix_ns = vec![2usize, 8, 24, 48, 96];
    let mut tag = String::new();
    let mut ab = false;
    let mut cache_limit_mb = 64usize; // SafetensorsReranker::load_dir_with_loras caps the MLX buffer cache at 64 MiB
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = |w: &str| args.next().ok_or_else(|| anyhow!("{w} needs a value"));
        match a.as_str() {
            "--out" => out_path = Some(PathBuf::from(val("--out")?)),
            "--iters" => iters = val("--iters")?.parse()?,
            "--warmup" => warmup = val("--warmup")?.parse()?,
            "--only" => only = val("--only")?.split(',').map(str::to_string).collect(),
            "--b" => bs = parse_list(&val("--b")?)?,
            "--kv" => kvs = parse_list(&val("--kv")?)?,
            "--m" => ms = parse_list(&val("--m")?)?,
            "--m-main" => m_main = val("--m-main")?.parse()?,
            "--prefix" => prefix_ns = parse_list(&val("--prefix")?)?,
            "--tag" => tag = val("--tag")?,
            "--ab" => ab = true,
            "--cache-limit-mb" => cache_limit_mb = val("--cache-limit-mb")?.parse()?,
            other => bail!("unknown argument {other}"),
        }
    }
    let out_path = out_path.ok_or_else(|| anyhow!("--out FILE.json is required"))?;
    let want = |name: &str| only.is_empty() || only.iter().any(|o| o == name);

    // as SafetensorsReranker::load_dir_with_loras does: cap the MLX buffer cache at 64 MiB
    // (default; see --cache-limit-mb)
    let _ = mlx_rs::memory::set_cache_limit(cache_limit_mb * 1024 * 1024);
    let dir = PathBuf::from(MODEL_DIR);
    let cfg: ModelConfig = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
    let model = MlxTransformer::load_safetensors_file(&cfg, &dir.join("model.safetensors"))
        .map_err(|e| anyhow!("{e}"))?;
    let vocab_tokens: Vec<String> = serde_json::from_slice(&fs::read(dir.join("vocab.json"))?)?;
    let vocab = CompactVocab::from_tokens(&vocab_tokens);
    let toks: Vec<u32> = vocab.encode(TEXT, false);
    anyhow::ensure!(toks.len() > 300, "need > 300 tokens, got {}", toks.len());
    let closure_ids: Vec<u32> = ["。", "，", "？", "！"]
        .into_iter()
        .filter_map(|p| vocab.token_id(p))
        .collect();
    let ctx = Ctx {
        model,
        toks,
        closure_ids,
        warmup,
        iters,
        ab,
    };

    let split = cfg!(feature = "split");
    anyhow::ensure!(!ab || split, "--ab needs the `split` build");
    let load_start = load_avg();
    let t_all = Instant::now();
    eprintln!(
        "oracle-bench: iters={iters} warmup={warmup} split={split} load(start)={load_start} \
         tag={tag:?}"
    );
    // global warm-up: JIT-compile the common kernels, settle clocks
    for _ in 0..5 {
        let mut c = MlxPrefixCache::new();
        ctx.model
            .ensure_prefix_cached_with_scales(&ctx.toks[..48], &[], &mut c)
            .map_err(|e| anyhow!("{e}"))?;
    }

    let mut results: Vec<Value> = Vec::new();
    if want("prefix") {
        bench_prefix(&ctx, &prefix_ns, &mut results)?;
    }
    if want("step") {
        bench_step(&ctx, &bs, &kvs, m_main, &mut results)?;
    }
    if want("msweep") {
        bench_m_sweep(&ctx, &ms, &mut results)?;
    }
    if want("nokv") {
        bench_nokv(&ctx, &bs, &kvs, &mut results)?;
    }
    if want("score") {
        bench_score(&ctx, &mut results)?;
    }
    if want("lora") {
        bench_lora(&ctx, &cfg, m_main, &mut results)?;
    }

    let mut cfg_map: BTreeMap<&str, Value> = BTreeMap::new();
    cfg_map.insert("cache_limit_mb", json!(cache_limit_mb));
    cfg_map.insert("ab", json!(ab));
    cfg_map.insert("iters", json!(iters));
    cfg_map.insert("warmup", json!(warmup));
    cfg_map.insert("B", json!(bs));
    cfg_map.insert("kv_len", json!(kvs));
    cfg_map.insert("M_main", json!(m_main));
    cfg_map.insert("M_sweep", json!(ms));
    cfg_map.insert("prefix_tokens", json!(prefix_ns));
    let doc = json!({
        "tool": "oracle-bench (apps/oracle-bench in the oracle tree)",
        "mode": if split { "split (chime-neural/oracle-timing: async_eval + eval, Instant stamps)" } else { "pristine (product eval path)" },
        "split": split,
        "tag": tag,
        "binary": std::env::current_exe().ok(),
        "unix_time_start": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        "load_avg_start": load_start,
        "load_avg_end": load_avg(),
        "wall_seconds": t_all.elapsed().as_secs_f64(),
        "config": cfg_map,
        "model_dir": MODEL_DIR,
        "n_prompt_tokens_available": ctx.toks.len(),
        "closure_ids": ctx.closure_ids,
        "percentiles": "linear interpolation between order statistics (numpy default); times in microseconds",
        "results": results,
    });
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_vec(&doc)?)?;
    eprintln!(
        "wrote {} ({:.1}s)",
        out_path.display(),
        t_all.elapsed().as_secs_f64()
    );
    Ok(())
}
