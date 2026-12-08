//! Candle arms of the shared neural test suites (ownership: WS-N). Every arm starts
//! `#[ignore = "candle engine not landed"]`; delete the attribute of a test when its gate goes
//! green. `cargo test -- --ignored` is the progress board of WS-N (and WS-E for the judge):
//!
//! ```text
//! CHIME_REQUIRE_FIXTURES=1 cargo test -p chime-neural --no-default-features \
//!     --features candle,conformance --lib -- --ignored
//! ```
//!
//! (`$CHIME_PORT/bin/candle-gates` runs every test in its own process, sets the fixture variables
//! and prints one table; see the `chime-golden` crate docs for the variables.) The suites, their
//! bodies and the macros are WS-T's (`test_support.rs`, `conformance.rs`, `golden.rs`, `lib.rs`);
//! this file only lists the candle arms.
//!
//! Note: `smart_punct_and_eagle_ghost_on_real_bundle` returns early unless `dist/base_neural` holds
//! the heads (it does not in a clean checkout), so a green result proves nothing there; WS-E's gate
//! for the heads is the `smart_punct` / `eagle` / `ghost_e2e` goldens.

// N.2: the generic Reranker / LoRA / Route-A tests of `lib.rs`, instantiated on RefBackend and
// MlxBackend there. They load the `TinyModelBuilder` demo bundle, so they need no fixtures.
crate::backend_tests! {
    on_candle for chime_candle::CandleBackend {
        should_load_safetensors_and_batch_score,
        should_mount_multi_lora_sidecar_and_shift_scores_with_routing,
        batched_candidate_scoring_matches_individual_and_poetic_cadence_routing,
        route_a_constrained_beam_and_incremental_kv_cache,
        smart_punct_and_eagle_ghost_on_real_bundle,
    }
}

// N.1: tiny random bundles (exact and SNLM heads, heterogeneous beams, chained steps, closure
// scoring) against the independent Python MLX oracle, within 2e-4. CHIME_SEAM_GOLDEN.
crate::conformance!(
    candle_backend_matches_python_mlx_oracle: chime_candle::CandleBackend
);

// N.1: the executable seam laws L1-L5 (prefix reuse, step == prefix path, batch == solo calls,
// immutable parents and chained children, candidate scoring) on the same tiny bundles.
crate::seam_laws!(
    candle_backend_obeys_the_seam_laws: chime_candle::CandleBackend
);

// N.1: the real Tier-1 model against the shared goldens, 145 checks within the calibrated
// tolerances. CHIME_REAL_GOLDEN_DIR may name `golden/neural` or its `alt_mlx_0.32.2` build (the
// MLX build Chime ships); run both.
crate::real_golden!(
    candle_reproduces_the_shared_real_goldens: chime_candle::CandleBackend
);

// E.3: a synthetic Tier-2 judge bundle (F32 and F16) loads, scores markers like the dense-f32
// reference and reranks through `Tier2Reranker`. Needs no fixtures.
crate::judge_roundtrip!(
    candle_judge_matches_the_reference_on_a_synthetic_bundle: chime_candle::CandleBackend
);

/// Engine-level tests of the candle LM on the `TinyModelBuilder` bundle (no fixtures needed): the
/// cost and error contracts of the seam that the shared suites above do not pin.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation
)]
mod engine {
    use std::{path::Path, time::Instant};

    use chime_candle::CandleBackend;

    use crate::{
        CausalLm, LoraMountSpec, LoraRouting, ModelConfig, NeuralBackend, PrefixCache,
        PrefixCacheOf, TinyModelBuilder, beam_decoder::BeamSearchConfig,
    };

    type Lm = <CandleBackend as NeuralBackend>::Lm;
    type Cache = PrefixCacheOf<CandleBackend>;

    /// A tiny bundle in a temporary directory and its model.
    fn tiny() -> (tempfile::TempDir, ModelConfig, Lm) {
        let dir = tempfile::tempdir().unwrap();
        TinyModelBuilder::write_demo_bundle(dir.path(), &[("端侧", "量化"), ("今天", "使用")])
            .unwrap();
        let cfg: ModelConfig =
            serde_json::from_slice(&std::fs::read(dir.path().join("config.json")).unwrap())
                .unwrap();
        let lm = Lm::load_dir(&cfg, dir.path()).unwrap();
        (dir, cfg, lm)
    }

    fn prefilled(lm: &Lm, ids: &[u32]) -> Cache {
        let mut cache = Cache::default();
        lm.ensure_prefix_cached_with_scales(ids, &[], &mut cache)
            .unwrap();
        cache
    }

    /// Gate N.5: cloning the KV handle of a 20-token context is a pair of reference-count bumps.
    #[test]
    fn beam_kv_clone_of_a_20_token_context_is_far_below_10_microseconds() {
        let (_dir, cfg, lm) = tiny();
        let ids: Vec<u32> = (0..20)
            .map(|i| 1 + i % (cfg.vocab_size as u32 - 1))
            .collect();
        let kv = prefilled(&lm, &ids).to_beam_kv();
        assert_eq!(kv.seq_len(), 20);
        let n = 200_000u32;
        let started = Instant::now();
        for _ in 0..n {
            std::hint::black_box(std::hint::black_box(&kv).clone());
        }
        let per_clone = started.elapsed() / n;
        eprintln!("BeamKv::clone + drop of a 20-token context: {per_clone:?}");
        assert!(
            per_clone < std::time::Duration::from_micros(10),
            "clone took {per_clone:?}"
        );
    }

    /// What the child of `a_hostile_layer_count_is_an_error_at_once` is told: the layer count.
    const HOSTILE_LAYERS: &str = "CHIME_NEURAL_HOSTILE_LAYERS";

    /// The child: a load of a bundle of one layer whose `config.json` says another count (nothing
    /// in the normal run of the test binary).
    #[test]
    fn child_loads_the_bundle_with_a_hostile_layer_count() {
        let Some(count) = chime_candle::hostile::child_value(HOSTILE_LAYERS) else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        TinyModelBuilder::write_demo_bundle(dir.path(), &[("端侧", "量化")]).unwrap();
        let mut cfg: ModelConfig =
            serde_json::from_slice(&std::fs::read(dir.path().join("config.json")).unwrap())
                .unwrap();
        let real = cfg.num_hidden_layers;
        cfg.num_hidden_layers = count.parse().unwrap();
        let started = Instant::now();
        let err = match Lm::load_dir(&cfg, dir.path()) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a bundle of {real} layers loaded with a count of {count}"),
        };
        // the first layer that the file lacks, not a count that the file does not back
        assert!(err.contains(&format!("model.layers.{real}")), "{err}");
        eprintln!("HOSTILE {count} layers: `{err}` in {:?}", started.elapsed());
    }

    /// The layer count of `config.json` is what a hostile pack says it is: the Pinyin engine's
    /// load with 50 million, 10^9 or `usize::MAX` layers is the error of the first layer that the
    /// file lacks, at once and with the memory of the file. The load runs in a child that is
    /// killed past 1 GiB or 20 s.
    #[test]
    fn a_hostile_layer_count_is_an_error_at_once() {
        for count in ["50000000", "1000000000", &usize::MAX.to_string()] {
            let run = chime_candle::hostile::run_test(
                "candle::tests::engine::child_loads_the_bundle_with_a_hostile_layer_count",
                &[(HOSTILE_LAYERS, count)],
                chime_candle::hostile::Limits {
                    rss_mib: 1024,
                    time: std::time::Duration::from_secs(20),
                },
            );
            eprintln!("pinyin, {count} layers: {run}");
            assert!(run.passed(), "{count} layers: {run}");
        }
    }

    /// Set for the child of
    /// `the_pinyin_load_reads_in_parallel_fuses_in_the_loader_and_computes_the_bounds`.
    const WIRING_CHILD: &str = "CHIME_NEURAL_WIRING_CHILD";

    /// The real Pinyin pack (`CHIME_REAL_MODEL_DIR`), when the fixtures are there.
    fn real_pack() -> Option<std::path::PathBuf> {
        let dir = std::env::var_os("CHIME_REAL_MODEL_DIR").map(std::path::PathBuf::from);
        if let Some(dir) = dir.filter(|d| d.join("model.safetensors").is_file()) {
            return Some(dir);
        }
        assert!(
            std::env::var_os("CHIME_REQUIRE_FIXTURES").is_none_or(|v| v.is_empty() || v == "0"),
            "CHIME_REQUIRE_FIXTURES is set but CHIME_REAL_MODEL_DIR (the Pinyin pack) is not"
        );
        eprintln!("SKIP: CHIME_REAL_MODEL_DIR (the Pinyin pack)");
        None
    }

    /// The Pinyin model computes in the dtype of the table of the TF32 policy
    /// (`chime_candle::tf32`): `f16` on a GPU, the dtype of the embedding rows of the shipped
    /// pack. The model never asks for TF32 (the Pinyin reranker is not one of the f32 engines: its
    /// products take the neural accelerators with or without it); a pack whose rows are `f32`
    /// would be one, and fails here until the policy says what it does.
    #[test]
    fn the_pinyin_model_computes_in_the_dtype_of_the_tf32_table() {
        let Some(dir) = real_pack() else {
            return;
        };
        let cfg: ModelConfig =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let lm = Lm::load_dir(&cfg, &dir).unwrap();
        assert_eq!(
            lm.dtype,
            chime_candle::tf32::Engine::Pinyin.gpu_activations(),
            "the activations of the Pinyin model changed: update \
             `chime_candle::tf32::Engine::gpu_activations` and `F32_ENGINES`"
        );
        assert!(!chime_candle::tf32::F32_ENGINES.contains(&chime_candle::tf32::Engine::Pinyin));
    }

    /// The child: loads the real pack (nothing in the normal run of the test binary).
    #[test]
    fn child_loads_the_real_pack() {
        if chime_candle::hostile::child_value(WIRING_CHILD).is_none() {
            return;
        }
        let dir = real_pack().unwrap();
        let cfg: ModelConfig =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let _lm = Lm::load_dir(&cfg, &dir).unwrap();
    }

    /// What the profile of the Pinyin engine's load shows when it loads through the options of the
    /// kit: the tensors are read on the threads of the loader (`chime-candle-load-*`), the QKV and
    /// gate/up projections come fused from the loader (no `fuse` phase in the layers), and the
    /// bounds of the norm check are computed from the bytes that were read (a `bounds` phase). The
    /// results are the same bit for bit without all of it. The load runs in a child process with
    /// `CHIME_CANDLE_LOAD_PROFILE=1` and the table is read from its stderr.
    #[test]
    fn the_pinyin_load_reads_in_parallel_fuses_in_the_loader_and_computes_the_bounds() {
        if real_pack().is_none() {
            return;
        }
        let run = chime_candle::hostile::run_test(
            "candle::tests::engine::child_loads_the_real_pack",
            &[(WIRING_CHILD, "1"), ("CHIME_CANDLE_LOAD_PROFILE", "1")],
            chime_candle::hostile::Limits {
                rss_mib: 4096,
                time: std::time::Duration::from_secs(120),
            },
        );
        assert!(run.passed(), "{run}");
        let rows = chime_candle::profile::parse_tables(&run.stderr);
        let phases: Vec<&str> = rows.iter().map(|r| r.phase.as_str()).collect();
        assert!(
            rows.iter().any(|r| r.phase == "read"
                && r.threads
                    .iter()
                    .any(|t| t.starts_with("chime-candle-load-"))),
            "no `read` phase on the threads of the loader: {rows:?}"
        );
        assert!(
            phases.contains(&"bounds"),
            "no `bounds` phase: the load did not ask for the bounds: {phases:?}"
        );
        assert!(
            !phases.contains(&"fuse"),
            "the layers concatenated projections that the loader should have fused: {phases:?}"
        );
    }

    /// Gate N.5: no `dyn` anywhere in the engine (code, not comments).
    #[test]
    fn the_engine_sources_have_no_dyn_dispatch() {
        for (name, src) in [
            ("lm.rs", include_str!("lm.rs")),
            ("loader.rs", include_str!("loader.rs")),
            ("prefix.rs", include_str!("prefix.rs")),
            ("prefix_plan.rs", include_str!("prefix_plan.rs")),
            ("beam.rs", include_str!("beam.rs")),
            ("lora.rs", include_str!("lora.rs")),
        ] {
            for (n, line) in src.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                assert!(
                    !code
                        .split(|c: char| !c.is_alphanumeric() && c != '_')
                        .any(|w| w == "dyn"),
                    "{name}:{}: dynamic dispatch in the engine: {line}",
                    n + 1
                );
            }
        }
    }

    /// B8: every failure is an error, never a panic (and a failed update empties the cache).
    #[test]
    fn failures_are_errors_and_a_failed_prefix_update_leaves_an_empty_cache() {
        let (dir, cfg, mut lm) = tiny();
        // loading
        assert!(Lm::load_dir(&cfg, &dir.path().join("missing")).is_err());
        assert!(Lm::load_file(&cfg, &dir.path().join("missing.safetensors")).is_err());
        let mut wrong = cfg.clone();
        wrong.vocab_size += 1;
        assert!(Lm::load_dir(&wrong, dir.path()).is_err(), "vocab mismatch");
        wrong = cfg.clone();
        wrong.num_key_value_heads = 3;
        assert!(
            Lm::load_dir(&wrong, dir.path()).is_err(),
            "bad head grouping"
        );
        // forwards and steps
        assert!(lm.forward_hidden_sequence(&[]).is_err());
        let cache = prefilled(&lm, &[1, 2, 3]);
        let root = cache.to_beam_kv();
        for (parents, toks, allowed) in [
            (vec![], vec![], vec![1_u32]),
            (vec![&root], vec![1, 2], vec![1]),
            (vec![&root], vec![1], vec![]),
        ] {
            let (lps, kvs) = lm
                .step_beams_gather_lps(&parents, &toks, &allowed, &[])
                .unwrap();
            assert!(lps.is_empty() && kvs.is_empty());
            assert_eq!(
                lm.step_beams_gather_lps_no_kv(&parents, &toks, &allowed, &[])
                    .unwrap(),
                Vec::<f32>::new()
            );
        }
        // an adapter that is not there, is not a safetensors file, or does not fit
        let spec = |id: &str, path: &Path| LoraMountSpec {
            id: id.into(),
            path: path.into(),
            scale: 1.0,
            routing: LoraRouting::Always,
        };
        assert!(lm.mount_lora(&spec("a", &dir.path().join("none"))).is_err());
        let junk = dir.path().join("junk.safetensors");
        std::fs::write(&junk, b"definitely not safetensors").unwrap();
        assert!(lm.mount_lora(&spec("a", &junk)).is_err());
        let narrow = dir.path().join("narrow.safetensors");
        TinyModelBuilder::write_demo_lora(&narrow, cfg.hidden_size + 2, cfg.intermediate_size, 2)
            .unwrap();
        assert!(lm.mount_lora(&spec("a", &narrow)).is_err(), "wrong width");
        assert_eq!(lm.lora_count(), 0, "failed mounts leave nothing behind");
        // re-mounting an id replaces it
        let good = dir.path().join("lora.safetensors");
        TinyModelBuilder::write_demo_lora(&good, cfg.hidden_size, cfg.intermediate_size, 3)
            .unwrap();
        lm.mount_lora(&spec("a", &good)).unwrap();
        lm.mount_lora(&spec("b", &good)).unwrap();
        lm.mount_lora(&spec("a", &good)).unwrap();
        let ids: Vec<&str> = lm.lora_adapters().map(|a| a.id).collect();
        assert_eq!(ids, ["b", "a"], "a re-mounted id moves to the end");
        // a prefix longer than the rotary tables fails cleanly and empties the cache
        let mut cache = prefilled(&lm, &[1, 2, 3]);
        let too_long = vec![1_u32; 5000];
        assert!(
            lm.ensure_prefix_cached_with_scales(&too_long, &[], &mut cache)
                .is_err()
        );
        assert!(cache.next_token_log_probs().is_empty() && cache.is_empty());
        lm.ensure_prefix_cached_with_scales(&[1, 2, 3], &[], &mut cache)
            .unwrap();
        assert_eq!(cache.next_token_log_probs().len(), cfg.vocab_size);
    }

    /// B2: children are values. They stay valid after their parents and the cache are gone, and
    /// two steps from a root equal the prefix path over the extended context.
    #[test]
    fn children_outlive_their_parents_and_agree_with_the_prefix_path() {
        let (_dir, cfg, lm) = tiny();
        assert!(
            cfg.snlm_log_z.is_none(),
            "the exact head is what the prefix path computes"
        );
        let allowed: Vec<u32> = (0..cfg.vocab_size as u32).collect();
        let (child, expected) = {
            let cache = prefilled(&lm, &[1, 2, 3]);
            let root = cache.to_beam_kv();
            let (_, kids) = lm
                .step_beams_gather_lps(&[&root], &[4], &allowed, &[])
                .unwrap();
            let after = prefilled(&lm, &[1, 2, 3, 4, 5]);
            (
                kids.into_iter().next().unwrap(),
                after.next_token_log_probs().to_vec(),
            )
        };
        assert_eq!(child.seq_len(), 4);
        let (lps, grand) = lm
            .step_beams_gather_lps(&[&child], &[5], &allowed, &[])
            .unwrap();
        assert_eq!(grand[0].seq_len(), 5);
        for (i, (&got, &want)) in lps.iter().zip(&expected).enumerate() {
            assert!((got - want).abs() < 2e-4, "id {i}: {got} vs {want}");
        }
    }

    /// Beams that die give their arena positions back although other handles of the arena stay
    /// alive (the replay cache of the beam search): the arena does not grow and the attention
    /// window stays at the size of what is alive.
    #[test]
    fn the_arena_does_not_grow_while_beams_come_and_go() {
        let (_dir, cfg, lm) = tiny();
        let allowed: Vec<u32> = (0..cfg.vocab_size as u32).collect();
        let cache = prefilled(&lm, &[1, 2, 3]);
        let arena = cache.arena.as_ref().unwrap();
        let initial = arena.capacity();
        // One lineage is always alive (like the replay cache) while 260 steps of two rows run.
        let mut kept = cache.to_beam_kv();
        for i in 0..260_u32 {
            let tok = 1 + i % 5;
            let root = cache.to_beam_kv();
            let (_, kids) = lm
                .step_beams_gather_lps(&[&kept, &root], &[tok, tok], &allowed[..4], &[])
                .unwrap();
            // the survivor is a child of the root: the previous one dies
            kept = kids.into_iter().nth(1).unwrap();
            assert!(
                arena.window() < 3 + 16 + 16,
                "step {i}: window {}",
                arena.window()
            );
        }
        assert_eq!(arena.capacity(), initial, "the arena never grew");
        assert_eq!(
            arena.live_positions(),
            3 + 1,
            "the prefix and the one survivor"
        );
    }

    /// A lineage that really is long (260 live positions) grows the arena once; the cache keeps
    /// using it in place (a prefix hit does not replace it), and the old handles keep stepping
    /// correctly, alone and mixed with fresh roots of the same arena.
    #[test]
    fn a_long_lineage_grows_the_arena_once_and_the_cache_keeps_it() {
        let (_dir, cfg, lm) = tiny();
        let allowed: Vec<u32> = (0..cfg.vocab_size as u32).collect();
        let mut cache = prefilled(&lm, &[1, 2, 3]);
        let initial = cache
            .arena
            .as_ref()
            .map(chime_candle::kv::KvArena::capacity)
            .unwrap();
        let mut kept = cache.to_beam_kv();
        let mut path = vec![1_u32, 2, 3];
        for i in 0..260_u32 {
            let tok = 1 + i % 5;
            let root = cache.to_beam_kv();
            let (_, kids) = lm
                .step_beams_gather_lps(&[&kept, &root], &[tok, tok], &allowed[..4], &[])
                .unwrap();
            kept = kids.into_iter().next().unwrap();
            path.push(tok);
        }
        let grown = cache
            .arena
            .as_ref()
            .map(chime_candle::kv::KvArena::capacity)
            .unwrap();
        assert!(grown > initial, "the arena grew: {initial} -> {grown}");
        // a prefix hit leaves the arena alone
        lm.ensure_prefix_cached_with_scales(&[1, 2, 3], &[], &mut cache)
            .unwrap();
        let after = cache
            .arena
            .as_ref()
            .map(chime_candle::kv::KvArena::capacity)
            .unwrap();
        assert_eq!(after, grown, "the cache keeps its arena");
        assert_eq!(cache.len(), 3);
        // the lineage still steps correctly: equal to the prefix path of its whole history
        let (lps, _) = lm
            .step_beams_gather_lps(&[&kept], &[4], &allowed, &[])
            .unwrap();
        path.push(4);
        let fresh = prefilled(&lm, &path);
        for (i, (&got, &want)) in lps.iter().zip(fresh.next_token_log_probs()).enumerate() {
            assert!((got - want).abs() < 2e-4, "id {i}: {got} vs {want}");
        }
        // and mixing it with a root of the same arena in one step is the same as stepping alone
        let root = cache.to_beam_kv();
        let (mixed, _) = lm
            .step_beams_gather_lps(&[&kept, &root], &[4, 4], &allowed, &[])
            .unwrap();
        let m = allowed.len();
        for i in 0..m {
            assert!((mixed[i] - lps[i]).abs() < 2e-4, "mixed row 0, id {i}");
        }
        let one = prefilled(&lm, &[1, 2, 3, 4]);
        for (i, &want) in one.next_token_log_probs().iter().enumerate() {
            assert!((mixed[m + i] - want).abs() < 2e-4, "mixed row 1, id {i}");
        }
    }

    /// The root of a cache that holds no token steps like a one-token prefix, and cannot be
    /// mixed with filled parents (an error, not a panic).
    #[test]
    fn the_root_of_an_empty_cache_is_a_valid_zero_length_context() {
        let (_dir, cfg, lm) = tiny();
        let allowed: Vec<u32> = (0..cfg.vocab_size as u32).collect();
        let empty = Cache::default().to_beam_kv();
        assert_eq!(empty.seq_len(), 0);
        let (lps, kids) = lm
            .step_beams_gather_lps(&[&empty, &empty], &[3, 3], &allowed, &[])
            .unwrap();
        assert!(kids.iter().all(|k| k.seq_len() == 1));
        let one = prefilled(&lm, &[3]);
        let want = one.next_token_log_probs();
        for row in 0..2 {
            for (i, &w) in want.iter().enumerate() {
                assert!((lps[row * allowed.len() + i] - w).abs() < 2e-4);
            }
        }
        let filled = prefilled(&lm, &[1, 2]).to_beam_kv();
        assert!(
            lm.step_beams_gather_lps(&[&empty, &filled], &[3, 3], &allowed, &[])
                .is_err()
        );
    }

    /// `lm_head_top1` (consumed by the EAGLE head) agrees with the cached distribution: the argmax
    /// over the ids above the two specials, with the probability renormalized over them.
    #[test]
    fn lm_head_top1_masks_the_special_tokens() {
        let (_dir, _cfg, lm) = tiny();
        let cache = prefilled(&lm, &[1, 2, 3]);
        let lps = cache.next_token_log_probs();
        let hidden = lm.forward_hidden_sequence(&[1, 2, 3]).unwrap();
        let last = hidden.tensor().narrow(1, 2, 1).unwrap();
        let (id, prob) = lm.lm_head_top1(&last).unwrap();
        let (best, best_lp) =
            lps.iter()
                .enumerate()
                .skip(2)
                .fold(
                    (0, f32::NEG_INFINITY),
                    |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc },
                );
        assert_eq!(id as usize, best);
        let lse = lps
            .iter()
            .skip(2)
            .map(|v| f64::from(*v).exp())
            .sum::<f64>()
            .ln();
        let want = (f64::from(best_lp) - lse).exp() as f32;
        assert!((prob - want).abs() < 1e-4, "{prob} vs {want}");
    }

    /// The beam config used by the product is untouched by the engine (a compile-time anchor for
    /// the `BeamSearchConfig` import used by the benchmark harness of this workstream).
    #[test]
    fn the_default_beam_config_is_constructible() {
        let _ = BeamSearchConfig::default();
    }
}
