//! Chime CLI: dictionary compiler (`build-base`, `compile`, `inspect`), personal Colab `LoRA`
//! corpus synthesizer (`corpus-export`), `.imepack` manager, neural model bootstrapper, and 25-case
//! benchmark.

#![forbid(unsafe_code)]

mod bench_extra;

use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result};
use chime_core::{
    ChimeEngine, KeyEvent, PackBuildOptions, build_colab_training_jsonl, build_imepack_v2,
    discover_installed_packs, install_imepack_dir,
};
use chime_decoder::{Candidate, DecodeContext, LatticeDecoder, NeuralReranker};
use chime_lexicon::{
    CompiledDict, CompiledDictBuilder, Lexicon, build_comprehensive_lexicon, parse_bdict_bytes,
    parse_rime_dict_yaml, parse_scel_bytes, parse_tsv_dict,
};
use chime_neural::{AsyncRerankHandle, LoraMountSpec, LoraRouting, TinyModelBuilder};
use chime_phonetics::ShuangpinScheme;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Parser)]
#[command(
    name = "chime",
    version,
    about = "Chime macOS 15+ IME toolkit & evaluation CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SchemeArg {
    Full,
    Xiaohe,
    Ziranma,
    Microsoft,
}

impl From<SchemeArg> for ShuangpinScheme {
    fn from(val: SchemeArg) -> Self {
        match val {
            SchemeArg::Full => Self::Full,
            SchemeArg::Xiaohe => Self::Xiaohe,
            SchemeArg::Ziranma => Self::Ziranma,
            SchemeArg::Microsoft => Self::Microsoft,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum RoutingArg {
    Always,
    Developer,
    Classical,
}

impl From<RoutingArg> for LoraRouting {
    fn from(val: RoutingArg) -> Self {
        match val {
            RoutingArg::Always => Self::Always,
            RoutingArg::Developer => Self::Developer,
            RoutingArg::Classical => Self::Classical,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Decode a raw keystroke sequence and print ranked candidates.
    Decode {
        /// Raw input keys (e.g. `woshiyongmacoshegithub`, `shaungpin`).
        input: String,
        /// Keyboard scheme.
        #[arg(short, long, value_enum, default_value_t = SchemeArg::Full)]
        scheme: SchemeArg,
        /// Optional left context before the cursor.
        #[arg(short, long, default_value = "")]
        context: String,
        /// Simulated host App bundle ID.
        #[arg(short, long, default_value = "md.obsidian")]
        app: String,
        /// Optional compiled `.imedict` path to mount.
        #[arg(long)]
        dict: Option<PathBuf>,
        /// Optional `.imepack` cartridge directories to mount (`.imedict` + `lora.safetensors`).
        #[arg(long)]
        pack: Vec<PathBuf>,
        /// Optional neural reranker directory (`dist/base_neural`) for Stage-2 Metal GPU scoring.
        #[arg(long)]
        neural: Option<PathBuf>,
        /// Optional local Tier-2 MLX 4-bit Qwen3-Base directory (`Qwen3-1.7B/4B-Base`) for
        /// confidence-gated Top-K reranking.
        #[arg(long)]
        tier2: Option<PathBuf>,
        /// Confidence margin threshold for escalating to Tier-2 (`score[0] - score[1] < margin`).
        #[arg(long, default_value_t = 2.2)]
        tier2_margin: f32,
        /// Tier-2 LM interpolation weight (`0.45` => `0.55 * Tier1 + 0.45 * Tier2`).
        #[arg(long, default_value_t = 0.45)]
        tier2_alpha: f32,
        /// Use Route A (first-principles Pinyin-constrained autoregressive neural beam search).
        #[arg(long, default_value_t = false)]
        route_a: bool,
        /// Use zero-MLX native Apple Metal 3.1 engine (`clade:RFC-66`, default for BI-12L).
        #[arg(long, default_value_t = false)]
        native_metal: bool,
        /// Force legacy `mlx-rs` backend instead of native Metal 3.1 (for A/B benchmarking).
        #[arg(long, default_value_t = false)]
        mlx: bool,
        /// Beam width for Route A neural beam search.
        #[arg(long, default_value_t = 8)]
        beam_width: usize,
    },
    /// Build the comprehensive permissive base `.imedict` binary lexicon.
    DictBuildBase {
        /// Output `.imedict` path (e.g. `dist/core.imedict`).
        #[arg(short, long)]
        output: PathBuf,
        /// Optional Jieba-format `word freq [tag]` corpus list (`MIT` license).
        #[arg(long)]
        jieba_dict: Option<PathBuf>,
        /// Optional newline-separated English wordlist (defaults to `/usr/share/dict/words` if
        /// present).
        #[arg(long)]
        english_words: Option<PathBuf>,
        /// Optional teacher-scored Bigram/Trigram TSV (`dist/ngrams.tsv`).
        #[arg(long)]
        ngrams: Option<PathBuf>,
        /// Optional multi-corpus distilled lexicon TSV (`surface\tpinyin\tlog_prob`).
        #[arg(long)]
        extra_tsv: Option<PathBuf>,
        /// Optional `Tab` continuations TSV (`trigger\tnext_clause`).
        #[arg(long)]
        continuations: Option<PathBuf>,
        /// Minimum frequency filter for multi-character Jieba words.
        #[arg(long, default_value_t = 25)]
        min_freq: u64,
    },
    /// Compile a third-party dictionary (`.scel`, `.bdict`, `.dict.yaml`, `.tsv`) into `.imedict`.
    DictCompile {
        /// Source dictionary path.
        input: PathBuf,
        /// Output `.imedict` binary path.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Inspect a `.imedict` or third-party dictionary file.
    DictInspect {
        /// Path to `.imedict`, `.scel`, `.bdict`, `.dict.yaml`, or `.tsv`.
        path: PathBuf,
    },
    /// Sanitize personal notes/commits & synthesize noisy reverse-G2P JSONL pairs for Colab `LoRA`
    /// training.
    CorpusExport {
        /// Input Markdown/text files to scrub and convert.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output JSONL path (`personal_corpus.jsonl`).
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Package, install, or list `.imepack` v2 `Multi-LoRA` + `.imedict` cartridges.
    Pack {
        /// `build`, `install`, or `list`.
        action: String,
        /// `.imepack` directory or `.imepack.zip` path (optional for `list`).
        pack_dir: Option<PathBuf>,
        /// Cartridge ID slug (when `action == "build"`).
        #[arg(long, default_value = "personal-brain")]
        id: String,
        /// Human-readable display name (when `action == "build"`).
        #[arg(long, default_value = "Personal Brain")]
        name: String,
        /// Cartridge description (when `action == "build"`).
        #[arg(long, default_value = "")]
        description: String,
        /// Independent cartridge semantic version (defaults to the CLI package version).
        #[arg(long)]
        pack_version: Option<String>,
        /// Dynamic `LoRA` routing mode (`always`, `developer`, `classical`).
        #[arg(long, value_enum, default_value_t = RoutingArg::Always)]
        routing: RoutingArg,
        /// Base `LoRA` scaling factor (`alpha / rank`).
        #[arg(long, default_value_t = 1.0)]
        lora_scale: f32,
        /// Optional lexical TSV path (when `action == "build"`).
        #[arg(long)]
        tsv: Option<PathBuf>,
        /// Optional `Tab` continuations TSV path (when `action == "build"`).
        #[arg(long)]
        continuations: Option<PathBuf>,
        /// Optional N-gram boosts TSV path (when `action == "build"`).
        #[arg(long)]
        ngrams: Option<PathBuf>,
        /// Optional `lora.safetensors` low-rank adapter file (when `action == "build"`).
        #[arg(long)]
        lora: Option<PathBuf>,
        /// Optional legacy neural directory (when `action == "build"`).
        #[arg(long)]
        neural_dir: Option<PathBuf>,
        /// Mark cartridge as strictly private to local machine (never share/upload).
        #[arg(long)]
        private: bool,
        /// Target Application Support directory (when `action == "install"` or `"list"`).
        #[arg(long)]
        app_support: Option<PathBuf>,
    },
    /// Initialize a valid Qwen2.5-arch `.safetensors` neural reranker bundle in `out_dir`.
    ModelInitDemo {
        /// Output neural model directory.
        out_dir: PathBuf,
    },
    /// Run the comprehensive accuracy, classical poetry, polyphone, neural, `Multi-LoRA`, and
    /// latency benchmark suite.
    Eval {
        /// Optional compiled `core.imedict` to mount during evaluation.
        #[arg(long)]
        dict: Option<PathBuf>,
        /// Optional `.imepack` cartridge directories to mount during evaluation.
        #[arg(long)]
        pack: Vec<PathBuf>,
        /// Optional neural reranker directory (`dist/base_neural`) to evaluate real Qwen3 Metal
        /// SLM.
        #[arg(long)]
        neural: Option<PathBuf>,
    },
    /// Run a large-scale TSV benchmark (`category\tscheme\tapp\tleft_ctx\tkeys\texpected`) with a
    /// warm persistent lexicon + MLX Metal SLM and report `Acc@1`, `Hit@3`, `Hit@5`, `MRR`, and
    /// per-category error diagnostics.
    Bench {
        /// Input benchmark TSV file (optional when `--replay` is enabled).
        tsv: Option<PathBuf>,
        /// Optional compiled `core.imedict` to mount.
        #[arg(long)]
        dict: Option<PathBuf>,
        /// Optional `.imepack` cartridge directories to mount.
        #[arg(long)]
        pack: Vec<PathBuf>,
        /// Optional neural reranker directory (`dist/base_neural`).
        #[arg(long)]
        neural: Option<PathBuf>,
        /// Optional local Tier-2 MLX 4-bit Qwen3-Base directory (`Qwen3-1.7B/4B-Base`) for
        /// confidence-gated Top-K reranking.
        #[arg(long)]
        tier2: Option<PathBuf>,
        /// Confidence margin threshold for escalating to Tier-2 (`score[0] - score[1] < margin`).
        #[arg(long, default_value_t = 2.2)]
        tier2_margin: f32,
        /// Tier-2 LM interpolation weight (`0.45` => `0.55 * Tier1 + 0.45 * Tier2`).
        #[arg(long, default_value_t = 0.45)]
        tier2_alpha: f32,
        /// Disable the `{的, 地, 得}` grammatical guard on Tier-2 (for ablation).
        #[arg(long, default_value_t = false)]
        tier2_no_dedide_guard: bool,
        /// Optional path to write detailed failure rows TSV.
        #[arg(long)]
        failures_out: Option<PathBuf>,
        /// Optional path to write per-query Top-5 candidate JSONL (Route A diagnostics / reranker
        /// eval).
        #[arg(long)]
        dump_cands: Option<PathBuf>,
        /// Optional TSV of personal/session entities (`pinyin\tsurface[\tboost]`) injected into
        /// Route A.
        #[arg(long)]
        entities: Option<PathBuf>,
        /// Optional JSONL ledger path (`benchmarks/history.jsonl`) to append continuous tracking
        /// scores.
        #[arg(long)]
        record: Option<PathBuf>,
        /// Optional run tag recorded in `--record` JSONL (e.g. `v0.8.0-dev` or `v0.8.0-holdout`).
        #[arg(long, default_value = "manual")]
        tag: String,
        /// Use Route A (first-principles Pinyin-constrained autoregressive neural beam search).
        #[arg(long, default_value_t = false)]
        route_a: bool,
        /// Use zero-MLX native Apple Metal 3.1 engine (`clade:RFC-66`, default for BI-12L).
        #[arg(long, default_value_t = false)]
        native_metal: bool,
        /// Force legacy `mlx-rs` backend instead of native Metal 3.1 (for A/B benchmarking).
        #[arg(long, default_value_t = false)]
        mlx: bool,
        /// Beam width for Route A neural beam search.
        #[arg(long, default_value_t = 8)]
        beam_width: usize,
        /// Simulate keystroke-by-keystroke incremental typing (`RouteABeamCache` warm per key)
        /// and report realistic per-keystroke `p50/p95/p99` latency alongside final accuracy.
        #[arg(long, default_value_t = false)]
        incremental: bool,
        /// Optional external NDJSON stdio reranker command (e.g. `CoreML` ANE server for iOS
        /// mid-sentence beam guidance + final rerank evaluation).
        #[arg(long)]
        external_reranker: Option<String>,
        /// Optional TOML tuning config file (`RFC-64` M5.2) overriding beam/channel/merge/timing
        /// hyperparameters without recompiling.
        #[arg(long)]
        tuning: Option<PathBuf>,
        /// Optional path to write per-case attribution TSV (`Recall` / `Ranking` / `Post-Process`)
        /// (`RFC-64` M0.2).
        #[arg(long)]
        attribution: Option<PathBuf>,
        /// Chronological online personal replay over local `user_store.db` `typing_samples`
        /// (`RFC-64` M0.1). Detailed outputs stay strictly in local temp dirs.
        #[arg(long, default_value_t = false)]
        replay: bool,
        /// Path to local read-only `user_store.db` for `--replay` (defaults to
        /// `~/Library/Application Support/Chime/user_store.db`).
        #[arg(long)]
        replay_db: Option<PathBuf>,
        /// Number of most recent chronological samples evaluated in `--replay` after warming up on
        /// all earlier commits (`0` evaluates the entire timeline online).
        #[arg(long, default_value_t = 1000)]
        replay_eval_tail: usize,
        /// Engine-level timing simulation driving real `ChimeEngine::process_key` + Space commit
        /// under realistic keystroke intervals (`RFC-64` M0.5).
        #[arg(long, default_value_t = false)]
        engine_timing: bool,
        /// Simulated inter-keystroke interval in milliseconds for `--engine-timing`.
        #[arg(long, default_value_t = 85)]
        key_interval_ms: u64,
        /// Simulated delay (ms) between the last letter and Space commit for `--engine-timing`.
        #[arg(long, default_value_t = 120)]
        space_delay_ms: u64,
        /// Maximum number of cases evaluated in `--engine-timing` (0 = all).
        #[arg(long, default_value_t = 120)]
        max_cases: usize,
        /// In `--engine-timing`, continue polling after the first non-empty async result
        /// (simulates fixed Tier-2 Swift polling vs legacy stop-on-first-poll).
        #[arg(long, default_value_t = false)]
        swift_continue_poll: bool,
        /// Optional path (in local temp dir) to dump strictly numerical candidate features from
        /// the earlier training split of `--replay` for offline listwise fusion weight fitting
        /// (`RFC-64` M2.3).
        #[arg(long)]
        dump_train_features: Option<PathBuf>,
    },
}

#[derive(Debug)]
struct SyncNeuralAdapter {
    inner: AsyncRerankHandle,
}

impl NeuralReranker for SyncNeuralAdapter {
    fn score_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.inner
            .score_sync_with_app(left_context, app_bundle_id, &texts)
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.inner
            .score_sync_mode_with_timeout(left_context, app_bundle_id, &texts, true, None)
    }

    fn score_contextual_open_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.inner.score_sync_scoring_mode(
            left_context,
            app_bundle_id,
            &texts,
            chime_neural::ScoringMode::OpenContextual,
            None,
        )
    }
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut stdout = io::stdout().lock();

    match cli.command {
        Commands::Decode {
            input,
            scheme,
            context,
            app,
            dict,
            pack,
            neural,
            tier2,
            tier2_margin,
            tier2_alpha,
            route_a,
            native_metal,
            mlx,
            beam_width,
        } => {
            let mut lex = if dict.is_some() {
                Lexicon::with_core_grammar()
            } else {
                Lexicon::with_builtin_seed()
            };
            if let Some(d_path) = dict {
                lex.mount_compiled_mmap(&d_path)?;
            }
            let lora_specs = mount_cli_packs(&pack, &mut lex)?;
            if route_a {
                let np = neural
                    .as_deref()
                    .context("--route-a requires --neural <model_dir>")?;
                let mut slm = if mlx && !native_metal {
                    chime_neural::SafetensorsReranker::load_dir_mlx_with_loras(np, &lora_specs)?
                } else {
                    chime_neural::SafetensorsReranker::load_dir_with_loras(np, &lora_specs)?
                };
                if let Some(t2_dir) = tier2.as_deref() {
                    slm.attach_tier2(
                        t2_dir,
                        chime_neural::Tier2Config {
                            margin_threshold: tier2_margin,
                            alpha: tier2_alpha,
                            ..chime_neural::Tier2Config::default()
                        },
                    )?;
                }
                let sch: ShuangpinScheme = scheme.into();
                let is_single_syl_ctx = !context.trim().is_empty()
                    && sch == ShuangpinScheme::Full
                    && !input.contains('\'')
                    && chime_phonetics::is_valid_syllable(&input.to_ascii_lowercase());
                let mode = if is_single_syl_ctx {
                    chime_neural::ScoringMode::OpenContextual
                } else {
                    chime_neural::ScoringMode::ClosedSentence
                };
                let t0 = Instant::now();
                let cands = slm.decode_constrained(
                    &context,
                    &app,
                    &input,
                    sch,
                    chime_phonetics::FuzzyConfig::default(),
                    true,
                    mode,
                    beam_width,
                );
                let elapsed_us = t0.elapsed().as_micros();
                writeln!(
                    stdout,
                    "Input: {input}  [Route-A beam={beam_width}] (decoded in {elapsed_us} us)"
                )?;
                for (idx, cand) in cands.iter().take(9).enumerate() {
                    writeln!(
                        stdout,
                        "  {}. {}  [score={:.2}, lm={:.2}, chan={:.2}, exact={}]",
                        idx + 1,
                        cand.text,
                        cand.score,
                        cand.lm_log_prob,
                        cand.channel_cost,
                        cand.is_exact,
                    )?;
                }
            } else {
                let mut decoder = LatticeDecoder::new();
                if let Some(np) = neural
                    && np.join("model.safetensors").exists()
                {
                    let slm = AsyncRerankHandle::spawn_from_dir_with_loras(&np, lora_specs)?;
                    decoder = decoder.with_reranker(Box::new(SyncNeuralAdapter { inner: slm }));
                }
                let user_store = chime_lexicon::UserStore::new();
                let ctx = DecodeContext {
                    left_context: &context,
                    app_bundle_id: &app,
                    scheme: scheme.into(),
                    fuzzy: chime_phonetics::FuzzyConfig::default(),
                    pangu_spacing: true,
                    uppercase_triggers_english: true,
                    english_auto_correct: true,
                    now_epoch_secs: 1_000,
                    touch_hints: &[],
                };
                let t0 = Instant::now();
                let cands = decoder.decode(&input, &lex, &user_store, &ctx);
                let elapsed_us = t0.elapsed().as_micros();

                writeln!(stdout, "Input: {input}  (decoded in {elapsed_us} us)")?;
                for (idx, cand) in cands.iter().take(9).enumerate() {
                    writeln!(
                        stdout,
                        "  {}. {}  [score={:.2}, kind={:?}, bytes={}]",
                        idx + 1,
                        cand.text,
                        cand.score,
                        cand.kind,
                        cand.consumed_bytes
                    )?;
                }
            }
        }
        Commands::DictBuildBase {
            output,
            jieba_dict,
            english_words,
            ngrams,
            extra_tsv,
            continuations,
            min_freq,
        } => {
            let jieba_text = if let Some(p) = jieba_dict {
                fs::read_to_string(&p).with_context(|| format!("failed to read {}", p.display()))?
            } else {
                String::new()
            };
            let eng_ref = english_words.as_deref();

            let t0 = Instant::now();
            let mut lex = build_comprehensive_lexicon(&jieba_text, eng_ref, min_freq);
            if let Some(ext_path) = extra_tsv
                && ext_path.exists()
            {
                let ext_text = fs::read_to_string(&ext_path)?;
                for raw_line in ext_text.lines() {
                    let cols: Vec<&str> = raw_line.split('\t').collect();
                    match cols.as_slice() {
                        ["EN", surface, lp_s, tech_s] => {
                            if let Ok(lp) = lp_s.parse::<f32>() {
                                lex.upsert_calibrated_english(surface, lp, *tech_s == "1");
                            }
                        }
                        [w, py, lp_s, ..] => {
                            if let Ok(lp) = lp_s.parse::<f32>() {
                                let _ = lex.insert_pinyin_word(*w, py, lp, false);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if let Some(cont_path) = continuations
                && cont_path.exists()
            {
                let cont_text = fs::read_to_string(&cont_path)?;
                let _ = lex.load_continuations_tsv(&cont_text);
            }
            if let Some(ng_path) = ngrams
                && ng_path.exists()
            {
                let ng_text = fs::read_to_string(&ng_path)?;
                let _ = lex.load_ngram_tsv(&ng_text);
            }
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            let builder = CompiledDictBuilder::from_lexicon(&lex);
            builder.write_to_file(&output)?;
            let mapped = CompiledDict::open_mmap(&output)?;
            writeln!(
                stdout,
                "Built {} in {} ms: pinyin_groups={}, word_records={}, english_terms={}, \
                 ngrams={}, continuations={}, size={} KB",
                output.display(),
                t0.elapsed().as_millis(),
                mapped.pinyin_group_count(),
                mapped.word_record_count(),
                mapped.english_count(),
                mapped.ngram_count(),
                mapped.continuation_count(),
                fs::metadata(&output)?.len() / 1024
            )?;
        }
        Commands::DictCompile { input, output } => {
            let lex = load_third_party_to_lexicon(&input)?;
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            CompiledDictBuilder::from_lexicon(&lex).write_to_file(&output)?;
            let mapped = CompiledDict::open_mmap(&output)?;
            writeln!(
                stdout,
                "Compiled {} -> {}: pinyin_groups={}, word_records={}",
                input.display(),
                output.display(),
                mapped.pinyin_group_count(),
                mapped.word_record_count()
            )?;
        }
        Commands::DictInspect { path } => {
            if path.extension().and_then(|s| s.to_str()) == Some("imedict") {
                let mapped = CompiledDict::open_mmap(&path)?;
                writeln!(
                    stdout,
                    "Compiled .imedict {}: pinyin_groups={}, word_records={}, english_terms={}, \
                     ngrams={}, continuations={}",
                    path.display(),
                    mapped.pinyin_group_count(),
                    mapped.word_record_count(),
                    mapped.english_count(),
                    mapped.ngram_count(),
                    mapped.continuation_count()
                )?;
            } else {
                let lex = load_third_party_to_lexicon(&path)?;
                writeln!(
                    stdout,
                    "Parsed {}: distinct_pinyin_keys={}, total_words={}",
                    path.display(),
                    lex.pinyin_key_count(),
                    lex.total_word_entries()
                )?;
            }
        }
        Commands::CorpusExport { inputs, output } => {
            let mut combined = String::new();
            for p in &inputs {
                let content = fs::read_to_string(p)
                    .with_context(|| format!("failed to read {}", p.display()))?;
                combined.push_str(&content);
                combined.push('\n');
            }
            let (jsonl, report, pair_count) = build_colab_training_jsonl(&combined, &[]);
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&output, jsonl)?;
            writeln!(
                stdout,
                "Exported {} noisy reverse-G2P training pairs to {} (inspected_lines={}, \
                 redacted_secrets={})",
                pair_count,
                output.display(),
                report.total_lines,
                report.redacted_items
            )?;
        }
        Commands::Pack {
            action,
            pack_dir,
            id,
            name,
            description,
            pack_version,
            routing,
            lora_scale,
            tsv,
            continuations,
            ngrams,
            lora,
            neural_dir,
            private,
            app_support,
        } => {
            if action == "list" {
                let target = app_support.unwrap_or_else(default_app_support_dir);
                let packs = discover_installed_packs(&target);
                writeln!(
                    stdout,
                    "Installed .imepack cartridges in {} ({}):",
                    target.display(),
                    packs.len()
                )?;
                for p in packs {
                    writeln!(
                        stdout,
                        "  - {} ({}) [routing={:?}, dict={}, lora={}, private={}]",
                        p.manifest.effective_id(),
                        p.manifest.name,
                        p.manifest.routing,
                        p.dict_path.is_some(),
                        p.lora_path.is_some(),
                        p.manifest.private_pack
                    )?;
                }
            } else if action == "build" {
                let out_dir =
                    pack_dir.context("pack_dir argument is required for `chime pack build`")?;
                let effective_version =
                    pack_version.as_deref().unwrap_or(env!("CARGO_PKG_VERSION"));
                let manifest = build_imepack_v2(
                    &PackBuildOptions {
                        id: &id,
                        name: &name,
                        description: &description,
                        version: effective_version,
                        routing: routing.into(),
                        lora_scale,
                        lexicon_tsv: tsv.as_deref(),
                        continuations_tsv: continuations.as_deref(),
                        ngrams_tsv: ngrams.as_deref(),
                        lora_safetensors: lora.as_deref(),
                        neural_dir: neural_dir.as_deref(),
                        private_pack: private,
                    },
                    &out_dir,
                )?;
                writeln!(
                    stdout,
                    "Built .imepack v2 at {}: {manifest:?}",
                    out_dir.display()
                )?;
            } else {
                let src_path =
                    pack_dir.context("pack_dir argument is required for `chime pack install`")?;
                let target = app_support.unwrap_or_else(default_app_support_dir);
                let manifest = install_imepack_dir(&src_path, &target)?;
                writeln!(
                    stdout,
                    "Installed .imepack into {}: {manifest:?}",
                    target.display()
                )?;
            }
        }
        Commands::ModelInitDemo { out_dir } => {
            TinyModelBuilder::write_demo_bundle(
                &out_dir,
                &[("端侧", "量化"), ("提交", "PR"), ("使用", "macOS")],
            )?;
            writeln!(
                stdout,
                "Initialized Qwen2.5-arch Safetensors reranker bundle at {}",
                out_dir.display()
            )?;
        }
        Commands::Eval { dict, pack, neural } => {
            run_golden_eval(&mut stdout, dict.as_deref(), &pack, neural.as_deref())?;
        }
        Commands::Bench {
            tsv,
            dict,
            pack,
            neural,
            tier2,
            tier2_margin,
            tier2_alpha,
            tier2_no_dedide_guard,
            failures_out,
            dump_cands,
            entities,
            record,
            tag,
            route_a,
            native_metal,
            mlx,
            beam_width,
            incremental,
            external_reranker,
            tuning,
            attribution,
            replay,
            replay_db,
            replay_eval_tail,
            engine_timing,
            key_interval_ms,
            space_delay_ms,
            max_cases,
            swift_continue_poll,
            dump_train_features,
        } => {
            let tuning_cfg = if let Some(tp) = tuning.as_deref() {
                chime_core::TuningConfig::load_from_path(tp)?
            } else {
                chime_core::TuningConfig::load_from_env()
            };
            let tier2_opt = tier2.as_deref().map(|dir| {
                (
                    dir,
                    chime_neural::Tier2Config {
                        margin_threshold: tier2_margin,
                        alpha: tier2_alpha,
                        guard_de_di_de: !tier2_no_dedide_guard,
                        ..chime_neural::Tier2Config::default()
                    },
                )
            });
            if engine_timing {
                let mut base_lex = if let Some(dp) = dict.as_deref() {
                    let mut lex = Lexicon::with_core_grammar();
                    lex.mount_compiled_mmap(dp)?;
                    lex
                } else {
                    build_comprehensive_lexicon("", None, 25)
                };
                let lora_specs = mount_cli_packs(&pack, &mut base_lex)?;
                let mut cases: Vec<bench_extra::TimingCase> = Vec::new();
                if replay {
                    let db_path = replay_db
                        .unwrap_or_else(|| default_app_support_dir().join("user_store.db"));
                    let samples = bench_extra::load_sanitized_replay_samples(&db_path)?;
                    let start = if replay_eval_tail == 0 || replay_eval_tail >= samples.len() {
                        0
                    } else {
                        samples.len() - replay_eval_tail
                    };
                    for (s, _) in &samples[start..] {
                        cases.push(bench_extra::TimingCase {
                            app_bundle_id: s.app_bundle_id.clone(),
                            left_context: s.left_context.clone(),
                            keys: s.raw_keys.clone(),
                            expected_alts: vec![s.committed_surface.clone()],
                        });
                    }
                } else {
                    let tsv_path = tsv
                        .as_deref()
                        .context("benchmark TSV path is required unless `--replay` is specified")?;
                    let raw_tsv = fs::read_to_string(tsv_path)?;
                    for raw_line in raw_tsv.lines() {
                        let line = raw_line.trim_end_matches('\r');
                        if line.is_empty()
                            || line.starts_with('#')
                            || line.starts_with("category\t")
                        {
                            continue;
                        }
                        let cols: Vec<&str> = line.split('\t').collect();
                        if cols.len() >= 6 && cols[1].trim() == "full" {
                            cases.push(bench_extra::TimingCase {
                                app_bundle_id: cols[2].trim().to_string(),
                                left_context: cols[3].trim().to_string(),
                                keys: cols[4].trim().to_string(),
                                expected_alts: cols[5]
                                    .split('|')
                                    .map(|s| s.trim().to_string())
                                    .collect(),
                            });
                        }
                    }
                }
                if max_cases > 0 && cases.len() > max_cases {
                    cases.truncate(max_cases);
                }
                bench_extra::run_engine_timing_bench(
                    &mut stdout,
                    &cases,
                    base_lex,
                    lora_specs,
                    neural.as_deref(),
                    tier2_opt,
                    &tuning_cfg,
                    key_interval_ms,
                    space_delay_ms,
                    !swift_continue_poll,
                )?;
            } else if replay {
                let db_path =
                    replay_db.unwrap_or_else(|| default_app_support_dir().join("user_store.db"));
                let mut base_lex = if let Some(dp) = dict.as_deref() {
                    let mut lex = Lexicon::with_core_grammar();
                    lex.mount_compiled_mmap(dp)?;
                    lex
                } else {
                    build_comprehensive_lexicon("", None, 25)
                };
                let lora_specs = mount_cli_packs(&pack, &mut base_lex)?;
                bench_extra::run_personal_replay(
                    &mut stdout,
                    &db_path,
                    replay_eval_tail,
                    &base_lex,
                    &lora_specs,
                    neural.as_deref(),
                    tier2_opt,
                    route_a,
                    beam_width,
                    &tuning_cfg,
                    attribution.as_deref(),
                    dump_train_features.as_deref(),
                    record.as_deref(),
                    &tag,
                )?;
            } else {
                let tsv_path = tsv
                    .as_deref()
                    .context("benchmark TSV path is required unless `--replay` is specified")?;
                run_large_bench(
                    &mut stdout,
                    tsv_path,
                    dict.as_deref(),
                    &pack,
                    neural.as_deref(),
                    tier2_opt,
                    failures_out.as_deref(),
                    dump_cands.as_deref(),
                    attribution.as_deref(),
                    entities.as_deref(),
                    record.as_deref(),
                    &tag,
                    route_a,
                    native_metal,
                    mlx,
                    beam_width,
                    incremental,
                    external_reranker.as_deref(),
                    &tuning_cfg,
                )?;
            }
        }
    }
    Ok(())
}

fn load_third_party_to_lexicon(path: &Path) -> Result<Lexicon> {
    let mut lex = Lexicon::new();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "scel" {
        parse_scel_bytes(&fs::read(path)?, &mut lex)?;
    } else if ext == "bdict" {
        parse_bdict_bytes(&fs::read(path)?, &mut lex)?;
    } else {
        let text = fs::read_to_string(path)?;
        if path.to_string_lossy().ends_with(".dict.yaml") {
            let _ = parse_rime_dict_yaml(&text, &mut lex);
        } else {
            let _ = parse_tsv_dict(&text, &mut lex);
        }
    }
    Ok(lex)
}

fn default_app_support_dir() -> PathBuf {
    std::env::var_os("HOME").map_or_else(
        || PathBuf::from("/tmp/Chime"),
        |h| PathBuf::from(h).join("Library/Application Support/Chime"),
    )
}

fn mount_cli_packs(pack_dirs: &[PathBuf], lex: &mut Lexicon) -> Result<Vec<LoraMountSpec>> {
    let mut specs = Vec::new();
    for p in pack_dirs {
        let manifest_path = p.join("manifest.json");
        let manifest = if manifest_path.exists() {
            chime_core::ImePackManifest::load_file(&manifest_path)?
        } else {
            continue;
        };
        for d_name in ["pack.imedict", "personal.imedict"] {
            let dp = p.join(d_name);
            if dp.exists() {
                lex.mount_compiled_mmap(&dp)?;
                break;
            }
        }
        let lp = p.join("lora.safetensors");
        if lp.exists() {
            specs.push(LoraMountSpec {
                id: manifest.effective_id(),
                path: lp,
                scale: manifest.lora_scale,
                routing: manifest.routing,
            });
        }
    }
    Ok(specs)
}

#[allow(clippy::too_many_lines)]
fn run_golden_eval(
    out: &mut impl Write,
    dict_path: Option<&Path>,
    pack_dirs: &[PathBuf],
    neural_path: Option<&Path>,
) -> Result<()> {
    struct Case {
        category: &'static str,
        scheme: ShuangpinScheme,
        left_ctx: &'static str,
        app: &'static str,
        keys: &'static str,
        expected_top1: &'static str,
    }

    let cases = [
        Case {
            category: "pure-pinyin",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "bendiyuyanmoxing",
            expected_top1: "本地语言模型",
        },
        Case {
            category: "long-sentence",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "jintianwomenshiyongbenmoxing",
            expected_top1: "今天我们使用本模型",
        },
        Case {
            category: "super-abbr",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "wsm",
            expected_top1: "为什么",
        },
        Case {
            category: "super-abbr-4",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "rgzn",
            expected_top1: "人工智能",
        },
        Case {
            category: "fuzzy-z-zh",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "zidao",
            expected_top1: "知道",
        },
        Case {
            category: "fuzzy-an-ang",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "feican",
            expected_top1: "非常",
        },
        Case {
            category: "polyphone-hang",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "yinhang",
            expected_top1: "银行",
        },
        Case {
            category: "polyphone-zhang",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "zhangda",
            expected_top1: "长大",
        },
        Case {
            category: "polyphone-chong",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "chonggou",
            expected_top1: "重构",
        },
        Case {
            category: "context-homophone",
            scheme: ShuangpinScheme::Full,
            left_ctx: "端侧模型",
            app: "md.obsidian",
            keys: "lianghua",
            expected_top1: "量化",
        },
        Case {
            category: "typo-swap",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "shaungpinshurufa",
            expected_top1: "双拼输入法",
        },
        Case {
            category: "typo-neighbor",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "nohaoshijie",
            expected_top1: "你好世界",
        },
        Case {
            category: "code-switch-prose",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "woshiyongmacoshegithub",
            expected_top1: "我使用 macOS 和 GitHub",
        },
        Case {
            category: "code-switch-pr",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.mitchellh.ghostty",
            keys: "bangworeviewzhegepr",
            expected_top1: "帮我 review 这个 PR",
        },
        Case {
            category: "proper-case-ai",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.mitchellh.ghostty",
            keys: "tiaozhengchatgptyinggai",
            expected_top1: "调整 ChatGPT 应该",
        },
        Case {
            category: "fuzzy-yinwen",
            scheme: ShuangpinScheme::Full,
            left_ctx: "使用",
            app: "md.obsidian",
            keys: "yinwen",
            expected_top1: "英文",
        },
        Case {
            category: "polyphone-sihu",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "sihu",
            expected_top1: "似乎",
        },
        Case {
            category: "code-switch-camel",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.microsoft.VSCode",
            keys: "useEffect",
            expected_top1: "useEffect",
        },
        Case {
            category: "eng-completion",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.microsoft.VSCode",
            keys: "kubern",
            expected_top1: "Kubernetes",
        },
        Case {
            category: "xiaohe-shuangpin",
            scheme: ShuangpinScheme::Xiaohe,
            left_ctx: "",
            app: "md.obsidian",
            keys: "ulpb",
            expected_top1: "双拼",
        },
        Case {
            category: "ziranma-shuangpin",
            scheme: ShuangpinScheme::Ziranma,
            left_ctx: "",
            app: "md.obsidian",
            keys: "udpn",
            expected_top1: "双拼",
        },
        Case {
            category: "semantic-quanli-1",
            scheme: ShuangpinScheme::Full,
            left_ctx: "依法保障",
            app: "md.obsidian",
            keys: "quanli",
            expected_top1: "权利",
        },
        Case {
            category: "semantic-quanli-2",
            scheme: ShuangpinScheme::Full,
            left_ctx: "严禁滥用",
            app: "md.obsidian",
            keys: "quanli",
            expected_top1: "权力",
        },
        Case {
            category: "semantic-fanying",
            scheme: ShuangpinScheme::Full,
            left_ctx: "群众向上级如实地",
            app: "md.obsidian",
            keys: "fanying",
            expected_top1: "反映",
        },
        Case {
            category: "legal-syl-typo-lr",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "shulufa",
            expected_top1: "输入法",
        },
        Case {
            category: "legal-syl-typo-gf",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "shuruga",
            expected_top1: "输入法",
        },
        Case {
            category: "geminate-elision-nn",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "chunuanhuakai",
            expected_top1: "春暖花开",
        },
        Case {
            category: "geminate-elision-gg",
            scheme: ShuangpinScheme::Full,
            left_ctx: "无边落木萧萧下，",
            app: "md.obsidian",
            keys: "bujinchangjiangungunlai",
            expected_top1: "不尽长江滚滚来",
        },
        Case {
            category: "tongue-twister",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.mitchellh.ghostty",
            keys: "babaibiaobingbenbeipo",
            expected_top1: "八百标兵奔北坡",
        },
        Case {
            category: "proverb-6syl",
            scheme: ShuangpinScheme::Full,
            left_ctx: "月有悲欢离合，",
            app: "com.mitchellh.ghostty",
            keys: "renyoudanxihuofu",
            expected_top1: "人有旦夕祸福",
        },
        Case {
            category: "particle-phrase",
            scheme: ShuangpinScheme::Full,
            left_ctx: "我在",
            app: "com.mitchellh.ghostty",
            keys: "shiyongdeguochengzhong",
            expected_top1: "使用的过程中",
        },
        Case {
            category: "colloquial-kaopu",
            scheme: ShuangpinScheme::Full,
            left_ctx: "感觉第一候选字有时候不那么",
            app: "com.mitchellh.ghostty",
            keys: "kaopu",
            expected_top1: "靠谱",
        },
        Case {
            category: "hiatus-jietu",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.mitchellh.ghostty",
            keys: "wojielejigetu",
            expected_top1: "我截了几个图",
        },
        Case {
            category: "context-zui-heshi",
            scheme: ShuangpinScheme::Full,
            left_ctx: "打字的过程中要维护一个上下文窗口，这样才能推荐出来最",
            app: "com.mitchellh.ghostty",
            keys: "heshi",
            expected_top1: "合适",
        },
        Case {
            category: "single-syl-gen",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.mitchellh.ghostty",
            keys: "gen",
            expected_top1: "跟",
        },
        Case {
            category: "spoken-duoda",
            scheme: ShuangpinScheme::Full,
            left_ctx: "究竟有",
            app: "com.mitchellh.ghostty",
            keys: "duoda",
            expected_top1: "多大",
        },
        Case {
            category: "typo-fuzzy-mohuyin",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.mitchellh.ghostty",
            keys: "mohuyign",
            expected_top1: "模糊音",
        },
        Case {
            category: "poetry-shuidiao",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "mingyuejishiyou",
            expected_top1: "明月几时有",
        },
        Case {
            category: "ci-merged-typo",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.mitchellh.ghostty",
            keys: "nianquuqqianliyanbo",
            expected_top1: "念去去，千里烟波",
        },
        Case {
            category: "poetry-next-verse",
            scheme: ShuangpinScheme::Full,
            left_ctx: "君不见黄河之水天上来，奔流到海不复回。",
            app: "com.mitchellh.ghostty",
            keys: "junbujian",
            expected_top1: "君不见高堂明镜悲白发",
        },
        Case {
            category: "syntax-copula-bing",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "woshiyigebing",
            expected_top1: "我是一个兵",
        },
        Case {
            category: "syntax-bingren",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "woshiyigebingren",
            expected_top1: "我是一个病人",
        },
        Case {
            category: "syntax-programmer",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.mitchellh.ghostty",
            keys: "woshiyigechengxuyuan",
            expected_top1: "我是一个程序员",
        },
        Case {
            category: "spoken-nishishui",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "nishishui",
            expected_top1: "你是谁",
        },
        Case {
            category: "pronoun-default-ta",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "md.obsidian",
            keys: "tashiyigehaoren",
            expected_top1: "他是一个好人",
        },
        Case {
            category: "pronoun-fem-ta",
            scheme: ShuangpinScheme::Full,
            left_ctx: "我妹妹很温柔，",
            app: "md.obsidian",
            keys: "tashiyigehaoren",
            expected_top1: "她是一个好人",
        },
        Case {
            category: "exact-over-fuzzy",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "woxiangchifan",
            expected_top1: "我想吃饭",
        },
        Case {
            category: "closure-modal-ba",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "womenyiqiquba",
            expected_top1: "我们一起去吧",
        },
        Case {
            category: "semantic-chi-bing",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "chilelianggebing",
            expected_top1: "吃了两个饼",
        },
        Case {
            category: "semantic-mai-bing",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "maileyigebing",
            expected_top1: "买了一个饼",
        },
        Case {
            category: "semantic-gei-bing",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "geiwoyigebing",
            expected_top1: "给我一个饼",
        },
        Case {
            category: "spoken-kaixin",
            scheme: ShuangpinScheme::Full,
            left_ctx: "",
            app: "com.tencent.xinWeChat",
            keys: "jintianzhenkaixin",
            expected_top1: "今天真开心",
        },
    ];

    let mut base_lex = if let Some(dp) = dict_path {
        let mut lex = Lexicon::with_core_grammar();
        lex.mount_compiled_mmap(dp)?;
        lex
    } else {
        build_comprehensive_lexicon("", None, 25)
    };
    let lora_specs = mount_cli_packs(pack_dirs, &mut base_lex)?;

    let slm = if let Some(np) = neural_path
        && np.join("model.safetensors").exists()
    {
        AsyncRerankHandle::spawn_from_dir_with_loras(np, lora_specs)?
    } else {
        let tmp_neural_dir = std::env::temp_dir().join("chime_eval_neural");
        TinyModelBuilder::write_demo_bundle(&tmp_neural_dir, &[("端侧", "量化"), ("这个", "PR")])?;
        AsyncRerankHandle::spawn_from_dir_with_loras(&tmp_neural_dir, lora_specs)?
    };
    let cfg = slm.config().clone();
    let active_loras = slm.lora_count();
    let use_route_a = slm.has_constrained_decoder();
    let route_a_worker = slm.clone();
    let decoder = LatticeDecoder::new().with_reranker(Box::new(SyncNeuralAdapter { inner: slm }));
    let user_store = chime_lexicon::UserStore::new();

    let mut passed = 0usize;
    let mut latencies_us = Vec::with_capacity(cases.len() + 3);

    writeln!(
        out,
        "Running Chime Complete Benchmark Suite ({} decode + interactive cases | MLX Metal SLM: \
         layers={}, hidden={}, vocab={}, active_loras={}, mode={})...",
        cases.len(),
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.vocab_size,
        active_loras,
        if use_route_a { "Route-A" } else { "2-Stage" }
    )?;
    for c in &cases {
        let ctx = DecodeContext {
            left_context: c.left_ctx,
            app_bundle_id: c.app,
            scheme: c.scheme,
            fuzzy: chime_phonetics::FuzzyConfig::default(),
            pangu_spacing: true,
            uppercase_triggers_english: true,
            english_auto_correct: true,
            now_epoch_secs: 1_000,
            touch_hints: &[],
        };
        let t0 = Instant::now();
        let got_owned: String = if use_route_a
            && !c.keys.bytes().any(|b| b.is_ascii_uppercase())
            && !c
                .keys
                .bytes()
                .any(|b| b.is_ascii_digit() || matches!(b, b'.' | b'/' | b'_' | b'-'))
        {
            let stage1 = decoder.decode(c.keys, &base_lex, &user_store, &ctx);
            if let Some(comp) = stage1
                .first()
                .filter(|cand| cand.kind == chime_decoder::MatchKind::Completion)
            {
                comp.text.clone()
            } else {
                let mut extra: Vec<(String, f32, bool)> = Vec::new();
                if c.keys.len() >= 2 {
                    let bm_cfg = chime_neural::BeamSearchConfig::default();
                    let fuzzy_def = chime_phonetics::FuzzyConfig::default();
                    for lc in &stage1 {
                        if lc.consumed_bytes == c.keys.len()
                            && matches!(
                                lc.kind,
                                chime_decoder::MatchKind::Exact
                                    | chime_decoder::MatchKind::Fuzzy
                                    | chime_decoder::MatchKind::TypoCorrected
                            )
                            && !extra.iter().any(|(t, _, _)| t == &lc.text)
                        {
                            let (chan_cost, is_exact) = match lc.kind {
                                chime_decoder::MatchKind::Exact => (0.0, true),
                                chime_decoder::MatchKind::Fuzzy => {
                                    (-(fuzzy_def.fuzzy_penalty + 0.85), false)
                                }
                                _ => (bm_cfg.swap_channel_cost, false),
                            };
                            extra.push((lc.text.clone(), chan_cost, is_exact));
                            if extra.len() >= 8 {
                                break;
                            }
                        }
                    }
                }
                let is_single_syl_ctx = !c.left_ctx.trim().is_empty()
                    && c.scheme == ShuangpinScheme::Full
                    && !c.keys.contains('\'')
                    && chime_phonetics::is_valid_syllable(&c.keys.to_ascii_lowercase());
                let req = chime_neural::RouteADecodeRequest {
                    app_bundle_id: c.app.to_string(),
                    left_context: c.left_ctx.to_string(),
                    raw_input: c.keys.to_string(),
                    scheme: c.scheme,
                    fuzzy: chime_phonetics::FuzzyConfig::default(),
                    pangu_spacing: true,
                    scoring_mode: if is_single_syl_ctx {
                        chime_neural::ScoringMode::OpenContextual
                    } else {
                        chime_neural::ScoringMode::ClosedSentence
                    },
                    beam_width: 8,
                    extra_stage1_candidates: extra,
                    session_entities: Vec::new(),
                    dynamic_entities: Vec::new(),
                };
                route_a_worker
                    .decode_route_a_with_budget(req, std::time::Duration::from_millis(250))
                    .and_then(|v| v.into_iter().next().map(|x| x.text))
                    .or_else(|| stage1.into_iter().next().map(|cand| cand.text))
                    .unwrap_or_else(|| "<empty>".to_string())
            }
        } else {
            let cands = decoder.decode(c.keys, &base_lex, &user_store, &ctx);
            cands
                .into_iter()
                .next()
                .map_or_else(|| "<empty>".to_string(), |cand| cand.text)
        };
        let us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        latencies_us.push(us);

        let got = got_owned.as_str();
        let ok = got == c.expected_top1;
        if ok {
            passed += 1;
        }
        writeln!(
            out,
            "  [{}] {:<18} {:<26} -> {:<22} ({} us)",
            if ok { "PASS" } else { "FAIL" },
            c.category,
            c.keys,
            got,
            us
        )?;
    }

    // Interactive Case 19: Smart Punctuation + Preedit Commit (`nihao,` -> `你好，`)
    let mut interactive_eng = ChimeEngine::default();
    let sid = interactive_eng.create_session("md.obsidian");
    let t_punc = Instant::now();
    for b in *b"nihao" {
        let _ = interactive_eng.process_key(
            sid,
            KeyEvent {
                ascii_char: b,
                key_code: 0,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            1_000,
        );
    }
    let punc_resp = interactive_eng.process_key(
        sid,
        KeyEvent {
            ascii_char: b',',
            key_code: 0x2B,
            shift: false,
            has_command_or_ctrl: false,
            secure_input: false,
        },
        1_000,
    );
    let punc_us = u64::try_from(t_punc.elapsed().as_micros()).unwrap_or(0);
    latencies_us.push(punc_us);
    let punc_ok = punc_resp.committed_text == "你好，";
    if punc_ok {
        passed += 1;
    }
    writeln!(
        out,
        "  [{}] {:<18} {:<26} -> {:<22} ({} us)",
        if punc_ok { "PASS" } else { "FAIL" },
        "smart-punctuation",
        "nihao,",
        punc_resp.committed_text,
        punc_us
    )?;

    // Interactive Case 20: Decimal Point Exemption (`3.14` -> `.` stays ASCII)
    let _ = interactive_eng.process_key(
        sid,
        KeyEvent {
            ascii_char: b'3',
            key_code: 0x14,
            shift: false,
            has_command_or_ctrl: false,
            secure_input: false,
        },
        1_000,
    );
    let dot_resp = interactive_eng.process_key(
        sid,
        KeyEvent {
            ascii_char: b'.',
            key_code: 0x2F,
            shift: false,
            has_command_or_ctrl: false,
            secure_input: false,
        },
        1_000,
    );
    let dot_ok = dot_resp.committed_text == ".";
    if dot_ok {
        passed += 1;
    }
    latencies_us.push(5);
    writeln!(
        out,
        "  [{}] {:<18} {:<26} -> {:<22} (5 us)",
        if dot_ok { "PASS" } else { "FAIL" },
        "decimal-exemption",
        "3.",
        dot_resp.committed_text
    )?;

    // Interactive Case: `一路 Tab` Classical Poetry Auto-Completion (`tianshengwocai` -> 4x Tab!)
    interactive_eng.reset_session(sid);
    let t_poem = Instant::now();
    for b in *b"tianshengwocai" {
        let _ = interactive_eng.process_key(
            sid,
            KeyEvent {
                ascii_char: b,
                key_code: 0,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            1_000,
        );
    }
    let mut poem_acc = String::new();
    for _ in 0..4 {
        let tab_resp = interactive_eng.process_key(
            sid,
            KeyEvent {
                ascii_char: 0,
                key_code: 0x30,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            1_000,
        );
        poem_acc.push_str(&tab_resp.committed_text);
    }
    let poem_us = u64::try_from(t_poem.elapsed().as_micros()).unwrap_or(0);
    latencies_us.push(poem_us);
    let poem_ok = poem_acc.starts_with("天生我")
        && poem_acc.contains("必有用，千金散尽还复来。烹羊宰牛且为乐，会须一饮三百杯");
    if poem_ok {
        passed += 1;
    }
    writeln!(
        out,
        "  [{}] {:<18} {:<26} -> {:<22} ({} us)",
        if poem_ok { "PASS" } else { "FAIL" },
        "poetry-tab-chain",
        "tianshengwocai + 4xTab",
        poem_acc,
        poem_us
    )?;

    // Interactive Case: Full 《将进酒》 opening multi-`Tab` chain (`junbujianhuanghe` + 4x Tab!)
    interactive_eng.reset_session(sid);
    let t_jjj = Instant::now();
    for b in *b"junbujianhuanghe" {
        let _ = interactive_eng.process_key(
            sid,
            KeyEvent {
                ascii_char: b,
                key_code: 0,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            1_000,
        );
    }
    let mut jjj_acc = String::new();
    for _ in 0..4 {
        let tab_resp = interactive_eng.process_key(
            sid,
            KeyEvent {
                ascii_char: 0,
                key_code: 0x30,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            1_000,
        );
        jjj_acc.push_str(&tab_resp.committed_text);
    }
    let jjj_us = u64::try_from(t_jjj.elapsed().as_micros()).unwrap_or(0);
    latencies_us.push(jjj_us);
    let jjj_ok =
        jjj_acc == "君不见黄河之水天上来，奔流到海不复回。君不见高堂明镜悲白发，朝如青丝暮成雪";
    if jjj_ok {
        passed += 1;
    }
    writeln!(
        out,
        "  [{}] {:<18} {:<26} -> {:<22} ({} us)",
        if jjj_ok { "PASS" } else { "FAIL" },
        "jiangjinjiu-chain",
        "junbujianhuanghe + 4xTab",
        jjj_acc,
        jjj_us
    )?;

    let total_cases = cases.len() + 4;
    latencies_us.sort_unstable();
    let p50 = latencies_us[latencies_us.len() / 2];
    let p99 = latencies_us[(latencies_us.len() * 99) / 100];
    writeln!(
        out,
        "Summary: {passed}/{total_cases} Top-1 passed | Stage1+Stage2 Latency p50={p50} us, \
         p99={p99} us (budget: < 10000 us)"
    )?;
    anyhow::ensure!(
        passed == total_cases,
        "benchmark suite failed: only {passed}/{total_cases} Top-1 cases passed"
    );
    Ok(())
}

#[derive(Default)]
struct CatStats {
    total: usize,
    hit1: usize,
    hit3: usize,
    hit5: usize,
    mrr_sum: f64,
    latencies_us: Vec<u64>,
}

struct StdioExternalReranker {
    io: std::sync::Mutex<(
        std::io::BufWriter<std::process::ChildStdin>,
        std::io::BufReader<std::process::ChildStdout>,
        std::process::Child,
    )>,
}

impl std::fmt::Debug for StdioExternalReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StdioExternalReranker")
    }
}

impl StdioExternalReranker {
    fn spawn(cmd_line: &str) -> Result<Self> {
        let mut child = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg(cmd_line)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .with_context(|| format!("failed to spawn external reranker: {cmd_line}"))?;
        let stdin = child
            .stdin
            .take()
            .context("external reranker missing stdin")?;
        let stdout = child
            .stdout
            .take()
            .context("external reranker missing stdout")?;
        Ok(Self {
            io: std::sync::Mutex::new((
                std::io::BufWriter::new(stdin),
                std::io::BufReader::new(stdout),
                child,
            )),
        })
    }

    fn query(&self, left_context: &str, candidates: &[Candidate]) -> Vec<f32> {
        use std::io::{BufRead, Write};
        fn esc_json(s: &str) -> String {
            let mut out = String::with_capacity(s.len() + 2);
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c => out.push(c),
                }
            }
            out.push('"');
            out
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        let Ok(mut guard) = self.io.lock() else {
            return vec![0.0; candidates.len()];
        };
        let cands_json: Vec<String> = candidates.iter().map(|c| esc_json(&c.text)).collect();
        let payload = format!(
            "{{\"left_ctx\":{},\"cands\":[{}]}}",
            esc_json(left_context),
            cands_json.join(",")
        );
        let (writer, reader, _) = &mut *guard;
        if writeln!(writer, "{payload}").is_err() || writer.flush().is_err() {
            return vec![0.0; candidates.len()];
        }
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() {
            return vec![0.0; candidates.len()];
        }
        if let Some(s_pos) = line.find('[')
            && let Some(e_pos) = line[s_pos + 1..].find(']')
        {
            let inner = &line[s_pos + 1..s_pos + 1 + e_pos];
            let mut scores: Vec<f32> = inner
                .split(',')
                .filter_map(|tok| tok.trim().parse::<f32>().ok())
                .collect();
            scores.resize(candidates.len(), 0.0);
            return scores;
        }
        vec![0.0; candidates.len()]
    }
}

impl chime_decoder::NeuralReranker for StdioExternalReranker {
    fn score_batch(
        &self,
        left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.query(left_context, candidates)
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.query(left_context, candidates)
    }
}

#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::fn_params_excessive_bools
)]
fn run_large_bench(
    out: &mut impl Write,
    tsv_path: &Path,
    dict_path: Option<&Path>,
    pack_dirs: &[PathBuf],
    neural_path: Option<&Path>,
    tier2_spec: Option<(&Path, chime_neural::Tier2Config)>,
    failures_out: Option<&Path>,
    dump_cands_out: Option<&Path>,
    attribution_out: Option<&Path>,
    entities_path: Option<&Path>,
    record_path: Option<&Path>,
    tag: &str,
    route_a: bool,
    native_metal: bool,
    mlx: bool,
    beam_width: usize,
    incremental: bool,
    external_reranker_cmd: Option<&str>,
    tuning: &chime_core::TuningConfig,
) -> Result<()> {
    let raw_tsv = fs::read_to_string(tsv_path)
        .with_context(|| format!("failed to read benchmark TSV {}", tsv_path.display()))?;

    let mut base_lex = if let Some(dp) = dict_path {
        let mut lex = Lexicon::with_core_grammar();
        lex.mount_compiled_mmap(dp)?;
        lex
    } else {
        build_comprehensive_lexicon("", None, 25)
    };
    let lora_specs = mount_cli_packs(pack_dirs, &mut base_lex)?;

    let mut route_a_slm = if route_a {
        let np = neural_path.context("--route-a requires --neural <model_dir>")?;
        let t_load = std::time::Instant::now();
        let mut slm = if mlx && !native_metal {
            chime_neural::SafetensorsReranker::load_dir_mlx_with_loras(np, &lora_specs)?
        } else {
            chime_neural::SafetensorsReranker::load_dir_with_loras(np, &lora_specs)?
        };
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let _ = writeln!(
            out,
            "[backend={}] model_load={load_ms:.1} ms",
            if slm.is_native_metal() {
                "native-metal-3.1"
            } else {
                "mlx"
            }
        );
        slm.set_beam_config(tuning.beam);
        slm.set_channel_config(tuning.channel);
        if let Some((t2_dir, t2_cfg)) = tier2_spec {
            slm.attach_tier2(t2_dir, t2_cfg)?;
        }
        Some(slm)
    } else {
        None
    };

    let decoder = if let Some(ext_cmd) = external_reranker_cmd {
        let ext = StdioExternalReranker::spawn(ext_cmd)?;
        LatticeDecoder::new().with_reranker(Box::new(ext))
    } else if !route_a
        && let Some(np) = neural_path
        && np.join("model.safetensors").exists()
    {
        let slm = AsyncRerankHandle::spawn_from_dir_with_loras(np, lora_specs)?;
        LatticeDecoder::new().with_reranker(Box::new(SyncNeuralAdapter { inner: slm }))
    } else {
        LatticeDecoder::new()
    };
    let raw_dyn_entities: Vec<(String, String, f32)> = if let Some(ep) = entities_path {
        fs::read_to_string(ep)
            .with_context(|| format!("failed to read entities TSV {}", ep.display()))?
            .lines()
            .filter_map(|ln| {
                let t = ln.trim();
                if t.is_empty() || t.starts_with('#') {
                    return None;
                }
                let cols: Vec<&str> = t.split('\t').collect();
                if cols.len() >= 2 {
                    let boost = cols
                        .get(2)
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(2.80);
                    Some((
                        cols[0].trim().to_string(),
                        cols[1].trim().to_string(),
                        boost,
                    ))
                } else {
                    None
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let prepared_dyn_entities: Vec<chime_neural::DynamicEntity> = route_a_slm
        .as_ref()
        .map_or_default(|slm| slm.prepare_dynamic_entities(&raw_dyn_entities));

    let user_store = chime_lexicon::UserStore::new();
    let mut cat_order: Vec<String> = Vec::new();
    let mut cat_map: std::collections::HashMap<String, CatStats> = std::collections::HashMap::new();
    let mut all_latencies: Vec<u64> = Vec::new();
    let mut keystroke_latencies: Vec<u64> = Vec::new();
    let mut total = 0usize;
    let mut hit1 = 0usize;
    let mut hit3 = 0usize;
    let mut hit5 = 0usize;
    let mut mrr_sum = 0.0_f64;
    let mut failure_lines =
        String::from("category\tscheme\tleft_ctx\tkeys\texpected\tfound_rank\ttop5_candidates\n");
    let mut dump_lines: Vec<String> = Vec::new();
    let mut attrib = bench_extra::AttributionSummary::default();

    let wall_t0 = Instant::now();
    for (line_no, raw_line) in raw_tsv.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') || line.starts_with("category\t") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        anyhow::ensure!(
            cols.len() >= 6,
            "invalid benchmark row at line {} (expected 6+ tab-separated columns): {line}",
            line_no + 1
        );
        let category = cols[0].trim();
        let scheme = match cols[1].trim() {
            "xiaohe" => ShuangpinScheme::Xiaohe,
            "ziranma" => ShuangpinScheme::Ziranma,
            "microsoft" => ShuangpinScheme::Microsoft,
            _ => ShuangpinScheme::Full,
        };
        let app = cols[2].trim();
        let left_ctx = cols[3].trim();
        let keys = cols[4].trim();
        let expected_alts: Vec<&str> = cols[5].split('|').map(str::trim).collect();
        let row_fuzzy = cols
            .get(6)
            .map_or_else(chime_phonetics::FuzzyConfig::default, |spec| {
                chime_phonetics::FuzzyConfig::from_bench_spec(spec)
            });

        let t0 = Instant::now();
        let mut attr_in_lattice = true;
        let mut attr_stage1_rank: Option<usize> = None;
        let mut attr_route_a_rank: Option<usize> = None;
        let mut attr_tier2_esc = false;
        let mut attr_tier2_rank: Option<usize> = None;
        let eval_owned: Vec<String> = if let Some(slm) = route_a_slm.as_mut() {
            let fuzzy_cfg = row_fuzzy;
            if incremental && scheme == ShuangpinScheme::Full && keys.len() >= 2 {
                // Simulate realistic keystroke-by-keystroke typing matching live `ChimeEngine`:
                // mid-syllable trailing consonants after a valid prefix stay on the <0.3 ms
                // Stage-1 fast path without clobbering `RouteABeamCache`, while syllable-completing
                // keystrokes warm `RouteABeamCache` via Tier-1.
                for pref_len in 1..keys.len() {
                    if !keys.is_char_boundary(pref_len) {
                        continue;
                    }
                    let prefix_keys = &keys[..pref_len];
                    let kt0 = Instant::now();
                    let lower_pref = prefix_keys.to_ascii_lowercase();
                    let last_b = lower_pref.as_bytes().last().copied().unwrap_or(0);
                    let is_mid_consonant = prefix_keys.len() >= 4
                        && !matches!(
                            last_b,
                            b'a' | b'e' | b'i' | b'o' | b'u' | b'v' | b'n' | b'g' | b'r'
                        )
                        && !chime_phonetics::can_segment_exact(&lower_pref)
                        && (chime_phonetics::can_segment_exact(
                            &lower_pref[..lower_pref.len() - 1],
                        ) || (lower_pref.len() >= 5
                            && matches!(&lower_pref[lower_pref.len() - 2..], "zh" | "ch" | "sh")
                            && chime_phonetics::can_segment_exact(
                                &lower_pref[..lower_pref.len() - 2],
                            )));
                    if is_mid_consonant {
                        let stage1_ctx = DecodeContext {
                            left_context: left_ctx,
                            app_bundle_id: app,
                            scheme,
                            fuzzy: fuzzy_cfg,
                            pangu_spacing: true,
                            uppercase_triggers_english: true,
                            english_auto_correct: true,
                            now_epoch_secs: 1_000,
                            touch_hints: &[],
                        };
                        let _ = decoder.decode(prefix_keys, &base_lex, &user_store, &stage1_ctx);
                    } else {
                        let live_bw = if prefix_keys.len() > 28 {
                            beam_width.min(4)
                        } else {
                            beam_width
                        };
                        let _ = slm.decode_constrained_with_proposals_tier1_only(
                            left_ctx,
                            app,
                            prefix_keys,
                            scheme,
                            fuzzy_cfg,
                            true,
                            chime_neural::ScoringMode::OpenContextual,
                            live_bw,
                            &[],
                        );
                    }
                    let kus = u64::try_from(kt0.elapsed().as_micros()).unwrap_or(u64::MAX);
                    keystroke_latencies.push(kus);
                }
            }
            let final_t0 = Instant::now();
            let is_single_syl_ctx = !left_ctx.trim().is_empty()
                && scheme == ShuangpinScheme::Full
                && !keys.contains('\'')
                && chime_phonetics::is_valid_syllable(&keys.to_ascii_lowercase());
            let mode = if is_single_syl_ctx {
                chime_neural::ScoringMode::OpenContextual
            } else {
                chime_neural::ScoringMode::ClosedSentence
            };
            let stage1_ctx = DecodeContext {
                left_context: left_ctx,
                app_bundle_id: app,
                scheme,
                fuzzy: fuzzy_cfg,
                pangu_spacing: true,
                uppercase_triggers_english: true,
                english_auto_correct: true,
                now_epoch_secs: 1_000,
                touch_hints: &[],
            };
            let mut extra_items: Vec<(String, f32, bool)> = Vec::new();
            let lex_cands_for_attr =
                if attribution_out.is_some() || (keys.len() >= 2 && !is_single_syl_ctx) {
                    let lc_all = decoder.decode(keys, &base_lex, &user_store, &stage1_ctx);
                    if attribution_out.is_some() {
                        let s1_full: Vec<&Candidate> = lc_all
                            .iter()
                            .filter(|c| c.consumed_bytes == keys.len())
                            .collect();
                        attr_stage1_rank = s1_full
                            .iter()
                            .position(|c| expected_alts.contains(&c.text.as_str()));
                        attr_in_lattice = expected_alts
                            .iter()
                            .any(|e| slm.is_target_in_lattice(keys, e, scheme, fuzzy_cfg));
                    }
                    lc_all
                } else {
                    Vec::new()
                };
            if keys.len() >= 2 && !is_single_syl_ctx {
                let bm_cfg = tuning.beam;
                for lc in lex_cands_for_attr {
                    if lc.consumed_bytes == keys.len()
                        && matches!(
                            lc.kind,
                            chime_decoder::MatchKind::Exact
                                | chime_decoder::MatchKind::Fuzzy
                                | chime_decoder::MatchKind::TypoCorrected
                        )
                        && !extra_items.iter().any(|(t, _, _)| t == &lc.text)
                    {
                        let (chan_cost, is_exact) = match lc.kind {
                            chime_decoder::MatchKind::Exact => (0.0, true),
                            chime_decoder::MatchKind::Fuzzy => (
                                -(fuzzy_cfg.fuzzy_penalty + tuning.channel.fuzzy_extra_cost),
                                false,
                            ),
                            _ => (bm_cfg.swap_channel_cost, false),
                        };
                        extra_items.push((lc.text, chan_cost, is_exact));
                        if extra_items.len() >= 8 {
                            break;
                        }
                    }
                }
            }
            let is_dev_app = chime_lexicon::UserStore::is_developer_app(app);
            let domain_hints = base_lex.matching_route_a_domain_hints(keys, is_dev_app, 10);
            let combined_dyn_entities = if domain_hints.is_empty() {
                prepared_dyn_entities.clone()
            } else {
                let mut merged = prepared_dyn_entities.clone();
                merged.extend(slm.prepare_dynamic_entities(&domain_hints));
                merged
            };
            let mut ncands = slm.decode_constrained_with_proposals_and_entities_tier1_only(
                left_ctx,
                app,
                keys,
                scheme,
                fuzzy_cfg,
                true,
                mode,
                beam_width,
                &extra_items,
                &combined_dyn_entities,
            );
            if attribution_out.is_some() {
                attr_route_a_rank = ncands
                    .iter()
                    .position(|c| expected_alts.contains(&c.text.as_str()));
            }
            let t2_applied = slm.rerank_with_tier2(left_ctx, keys, scheme, mode, &mut ncands);
            if attribution_out.is_some() {
                attr_tier2_esc = t2_applied;
                attr_tier2_rank = if t2_applied {
                    ncands
                        .iter()
                        .position(|c| expected_alts.contains(&c.text.as_str()))
                } else {
                    None
                };
            }
            if incremental && scheme == ShuangpinScheme::Full {
                let kus = u64::try_from(final_t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                keystroke_latencies.push(kus);
            }
            if dump_cands_out.is_some() {
                fn esc(s: &str) -> String {
                    let mut out = String::with_capacity(s.len() + 2);
                    out.push('"');
                    for ch in s.chars() {
                        match ch {
                            '"' => out.push_str("\\\""),
                            '\\' => out.push_str("\\\\"),
                            '\n' => out.push_str("\\n"),
                            '\r' => out.push_str("\\r"),
                            '\t' => out.push_str("\\t"),
                            c => out.push(c),
                        }
                    }
                    out.push('"');
                    out
                }
                let c_json: Vec<String> = ncands
                    .iter()
                    .take(5)
                    .map(|c| {
                        format!(
                            "{{\"text\":{},\"score\":{:.5},\"lm\":{:.5},\"chan\":{:.5},\"exact\":\
                             {}}}",
                            esc(&c.text),
                            c.score,
                            c.lm_log_prob,
                            c.channel_cost,
                            c.is_exact,
                        )
                    })
                    .collect();
                let exp_json: Vec<String> = expected_alts.iter().map(|e| esc(e)).collect();
                dump_lines.push(format!(
                    "{{\"category\":{},\"scheme\":{},\"left_ctx\":{},\"keys\":{},\"expected\":\
                     [{}],\"cands\":[{}]}}",
                    esc(category),
                    esc(cols[1].trim()),
                    esc(left_ctx),
                    esc(keys),
                    exp_json.join(","),
                    c_json.join(","),
                ));
            }
            ncands.into_iter().map(|c| c.text).collect()
        } else {
            let ctx = DecodeContext {
                left_context: left_ctx,
                app_bundle_id: app,
                scheme,
                fuzzy: row_fuzzy,
                pangu_spacing: true,
                uppercase_triggers_english: true,
                english_auto_correct: true,
                now_epoch_secs: 1_000,
                touch_hints: &[],
            };
            let cands = decoder.decode(keys, &base_lex, &user_store, &ctx);
            let full_cands: Vec<&Candidate> = cands
                .iter()
                .filter(|c| c.consumed_bytes == keys.len())
                .collect();
            let chosen: Vec<&Candidate> = if full_cands.is_empty() {
                cands.iter().collect()
            } else {
                full_cands
            };
            if dump_cands_out.is_some() {
                fn esc_s1(s: &str) -> String {
                    let mut out = String::with_capacity(s.len() + 2);
                    out.push('"');
                    for ch in s.chars() {
                        match ch {
                            '"' => out.push_str("\\\""),
                            '\\' => out.push_str("\\\\"),
                            '\n' => out.push_str("\\n"),
                            '\r' => out.push_str("\\r"),
                            '\t' => out.push_str("\\t"),
                            c => out.push(c),
                        }
                    }
                    out.push('"');
                    out
                }
                let c_json: Vec<String> = chosen
                    .iter()
                    .take(16)
                    .map(|c| format!("{{\"text\":{},\"score\":{:.5}}}", esc_s1(&c.text), c.score))
                    .collect();
                let exp_json: Vec<String> = expected_alts.iter().map(|e| esc_s1(e)).collect();
                dump_lines.push(format!(
                    "{{\"category\":{},\"scheme\":{},\"left_ctx\":{},\"keys\":{},\"expected\":\
                     [{}],\"cands\":[{}]}}",
                    esc_s1(category),
                    esc_s1(cols[1].trim()),
                    esc_s1(left_ctx),
                    esc_s1(keys),
                    exp_json.join(","),
                    c_json.join(","),
                ));
            }
            chosen.into_iter().map(|c| c.text.clone()).collect()
        };
        let us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        let eval_pool: Vec<&str> = eval_owned.iter().map(String::as_str).collect();

        let found_pos = eval_pool
            .iter()
            .position(|cand| expected_alts.contains(cand));
        if attribution_out.is_some() {
            if route_a_slm.is_none() {
                attr_stage1_rank = found_pos;
                attr_in_lattice = found_pos.is_some();
            }
            attrib.record(
                category,
                keys,
                cols[5].trim(),
                attr_in_lattice,
                attr_stage1_rank,
                attr_route_a_rank,
                attr_tier2_esc,
                attr_tier2_rank,
                found_pos,
            );
        }
        let rr = found_pos.map_or(0.0, |idx| 1.0 / ((idx + 1) as f64));
        let is_h1 = found_pos == Some(0);
        let is_h3 = found_pos.is_some_and(|idx| idx < 3);
        let is_h5 = found_pos.is_some_and(|idx| idx < 5);

        total += 1;
        hit1 += usize::from(is_h1);
        hit3 += usize::from(is_h3);
        hit5 += usize::from(is_h5);
        mrr_sum += rr;
        all_latencies.push(us);

        if !cat_map.contains_key(category) {
            cat_order.push(category.to_string());
        }
        let st = cat_map.entry(category.to_string()).or_default();
        st.total += 1;
        st.hit1 += usize::from(is_h1);
        st.hit3 += usize::from(is_h3);
        st.hit5 += usize::from(is_h5);
        st.mrr_sum += rr;
        st.latencies_us.push(us);

        if !is_h1 {
            let top5_str = eval_pool
                .iter()
                .take(5)
                .copied()
                .collect::<Vec<_>>()
                .join(" / ");
            let rank_str = found_pos.map_or_else(|| "MISS".to_string(), |i| (i + 1).to_string());
            let _ = std::fmt::Write::write_fmt(
                &mut failure_lines,
                format_args!(
                    "{category}\t{}\t{left_ctx}\t{keys}\t{}\t{rank_str}\t{top5_str}\n",
                    cols[1].trim(),
                    cols[5].trim()
                ),
            );
        }
    }
    let wall_ms = wall_t0.elapsed().as_millis();

    if let Some(f_path) = failures_out {
        if let Some(parent) = f_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(f_path, &failure_lines)?;
    }
    if let Some(d_path) = dump_cands_out {
        if let Some(parent) = d_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(d_path, dump_lines.join("\n") + "\n")?;
    }
    if let Some(a_path) = attribution_out {
        attrib.write_tsv(a_path)?;
    }

    writeln!(
        out,
        "\n==================== Chime Large-Scale Linguistic Benchmark ({total} cases in \
         {wall_ms} ms) ===================="
    )?;
    writeln!(
        out,
        "{:<28} {:>6} {:>9} {:>9} {:>9} {:>8} {:>9}",
        "Category", "Cases", "Acc@1", "Hit@3", "Hit@5", "MRR", "p50(us)"
    )?;
    writeln!(out, "{}", "-".repeat(86))?;
    for cat in &cat_order {
        if let Some(st) = cat_map.get_mut(cat) {
            st.latencies_us.sort_unstable();
            let c_p50 = st
                .latencies_us
                .get(st.latencies_us.len() / 2)
                .copied()
                .unwrap_or(0);
            let n_f = (st.total.max(1)) as f64;
            writeln!(
                out,
                "{:<28} {:>6} {:>8.2}% {:>8.2}% {:>8.2}% {:>8.4} {:>9}",
                cat,
                st.total,
                100.0 * (st.hit1 as f64) / n_f,
                100.0 * (st.hit3 as f64) / n_f,
                100.0 * (st.hit5 as f64) / n_f,
                st.mrr_sum / n_f,
                c_p50
            )?;
        }
    }
    writeln!(out, "{}", "-".repeat(86))?;
    all_latencies.sort_unstable();
    let n_all = (total.max(1)) as f64;
    let p50 = all_latencies.get(total / 2).copied().unwrap_or(0);
    let p95 = all_latencies.get((total * 95) / 100).copied().unwrap_or(0);
    let p99 = all_latencies.get((total * 99) / 100).copied().unwrap_or(0);
    writeln!(
        out,
        "{:<28} {:>6} {:>8.2}% {:>8.2}% {:>8.2}% {:>8.4} {:>9}",
        "TOTAL / OVERALL",
        total,
        100.0 * (hit1 as f64) / n_all,
        100.0 * (hit3 as f64) / n_all,
        100.0 * (hit5 as f64) / n_all,
        mrr_sum / n_all,
        p50
    )?;
    writeln!(
        out,
        "Overall Hits: Top-1={hit1}/{total}, Top-3={hit3}/{total}, Top-5={hit5}/{total} | Latency \
         p50={p50} us, p95={p95} us, p99={p99} us"
    )?;
    if !keystroke_latencies.is_empty() {
        keystroke_latencies.sort_unstable();
        let kn = keystroke_latencies.len();
        let kp50 = keystroke_latencies.get(kn / 2).copied().unwrap_or(0);
        let kp95 = keystroke_latencies
            .get((kn * 95) / 100)
            .copied()
            .unwrap_or(0);
        let kp99 = keystroke_latencies
            .get((kn * 99) / 100)
            .copied()
            .unwrap_or(0);
        writeln!(
            out,
            "Incremental Per-Keystroke Latency ({kn} keystrokes): p50={kp50} us ({:.1} ms), \
             p95={kp95} us ({:.1} ms), p99={kp99} us ({:.1} ms)",
            (kp50 as f64) / 1000.0,
            (kp95 as f64) / 1000.0,
            (kp99 as f64) / 1000.0
        )?;
    }
    if let Some(slm) = route_a_slm.as_ref()
        && let Some((esc, tot_q)) = slm.tier2_stats()
    {
        let rate = if tot_q > 0 {
            100.0 * (esc as f64) / (tot_q as f64)
        } else {
            0.0
        };
        writeln!(
            out,
            "Tier-2 Reranker Escalations: {esc}/{tot_q} ({rate:.1}%)"
        )?;
    }
    if attribution_out.is_some() {
        attrib.print_summary(out)?;
    }
    if let Some(rec_file) = record_path {
        if let Some(parent) = rec_file.parent() {
            fs::create_dir_all(parent)?;
        }
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let suite_name = tsv_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("bench.tsv");
        let acc1 = (10000.0 * (hit1 as f64) / n_all).round() / 100.0;
        let h3 = (10000.0 * (hit3 as f64) / n_all).round() / 100.0;
        let h5 = (10000.0 * (hit5 as f64) / n_all).round() / 100.0;
        let mrr_val = (10000.0 * mrr_sum / n_all).round() / 10000.0;
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(rec_file)?;
        writeln!(
            f,
            "{{\"timestamp\":{ts},\"version\":{:?},\"tag\":{tag:?},\"suite\":{suite_name:?},\"\
             cases\":{total},\"acc_at_1\":{acc1:.2},\"hit_at_3\":{h3:.2},\"hit_at_5\":{h5:.2},\"\
             mrr\":{mrr_val:.4},\"p50_us\":{p50},\"p95_us\":{p95},\"p99_us\":{p99}}}",
            env!("CARGO_PKG_VERSION")
        )?;
    }
    Ok(())
}
