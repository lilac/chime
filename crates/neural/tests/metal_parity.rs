//! Numerical parity & micro-latency shootout between MLX (`MlxTransformer`) and Native Metal 3.1
//! (`MetalBi12lModel`) on identical `dist/base_neural` BI-12L weights (`clade:RFC-66`).

use std::{path::PathBuf, time::Instant};

use chime_metal::MetalBi12lModel;
use chime_neural::{CompactVocab, MlxPrefixCache, MlxTransformer, ModelConfig};

fn base_neural_dir() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = manifest_dir.join("../../dist/base_neural");
    if dir.join("model.safetensors").is_file() {
        Some(dir)
    } else {
        None
    }
}

#[test]
fn bi12l_native_metal_matches_mlx_logits_beams_and_candidates() {
    let Some(model_dir) = base_neural_dir() else {
        eprintln!("skipping metal parity test: dist/base_neural not present");
        return;
    };

    // 1. Cold load timing comparison
    let t0 = Instant::now();
    let cfg_bytes = std::fs::read(model_dir.join("config.json")).expect("read config.json");
    let cfg: ModelConfig = serde_json::from_slice(&cfg_bytes).expect("parse config.json");
    let vocab_bytes = std::fs::read(model_dir.join("vocab.json")).expect("read vocab.json");
    let tokens: Vec<String> = serde_json::from_slice(&vocab_bytes).expect("parse vocab.json");
    let vocab = CompactVocab::from_tokens(&tokens);
    let mlx_model = MlxTransformer::load_safetensors_dir(&cfg, &model_dir).expect("load MLX");
    let mlx_load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut metal_model = MetalBi12lModel::load_dir(&model_dir).expect("load Metal 3.1");
    let metal_load_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[LOAD] MLX={mlx_load_ms:.1} ms vs NativeMetal={metal_load_ms:.1} ms (device={}, \
         aot_metallib={} KB, weights={:.1} MiB)",
        metal_model.device_name(),
        chime_metal::MetalContext::aot_metallib_bytes() / 1024,
        metal_model.weight_bytes() as f64 / (1024.0 * 1024.0)
    );

    // 2. Prefix prefill parity (multi-token Chinese context)
    let prefix_ids = vocab.encode("今天天气真不错，我们一起去", true);
    let mut mlx_cache = MlxPrefixCache::default();
    mlx_model
        .ensure_prefix_cached(&prefix_ids, &mut mlx_cache)
        .expect("mlx prefill");
    metal_model
        .ensure_prefix_cached(&prefix_ids)
        .expect("metal prefill");

    let mlx_lps = mlx_cache.next_token_log_probs();
    let metal_lps = metal_model.next_token_log_probs();
    assert_eq!(mlx_lps.len(), metal_lps.len());
    let mut max_prefill_diff = 0.0_f32;
    let mut mean_prefill_diff = 0.0_f64;
    for (&a, &b) in mlx_lps.iter().zip(metal_lps.iter()) {
        let d = (a - b).abs();
        max_prefill_diff = max_prefill_diff.max(d);
        mean_prefill_diff += f64::from(d);
    }
    mean_prefill_diff /= mlx_lps.len() as f64;
    let mlx_top1 = mlx_lps
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    let metal_top1 = metal_lps
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    println!(
        "[PREFILL len={}] max_diff={max_prefill_diff:.5}, mean_diff={mean_prefill_diff:.6}, top1 \
         MLX={} ({:?}) vs Metal={} ({:?})",
        prefix_ids.len(),
        mlx_top1,
        tokens.get(mlx_top1),
        metal_top1,
        tokens.get(metal_top1)
    );
    assert_eq!(mlx_top1, metal_top1, "prefill top-1 token mismatch!");
    assert!(
        max_prefill_diff < 0.05,
        "prefill max_diff too large: {max_prefill_diff}"
    );

    // 3. Heterogeneous batched beam step parity (`B = 6` beams of varying suffix lengths 0..2)
    let seed_toks: Vec<u32> = ["公", "爬", "吃", "看", "玩", "买"]
        .iter()
        .filter_map(|s| vocab.encode(s, false).into_iter().next())
        .collect();
    let allowed: Vec<u32> = [
        "园", "山", "饭", "电", "游", "菜", "的", "了", "吧", "吗", "。", "，",
    ]
    .iter()
    .filter_map(|s| vocab.encode(s, false).into_iter().next())
    .collect();

    let mlx_root = mlx_cache.to_beam_kv();
    let metal_root = metal_model.root_beam_kv();

    // Step 1: 6 parallel beams from shared root
    let mlx_p1: Vec<_> = vec![&mlx_root; seed_toks.len()];
    let metal_p1: Vec<_> = vec![&metal_root; seed_toks.len()];
    let (mlx_lps1, mlx_c1) = mlx_model
        .step_beams_gather_lps(&mlx_p1, &seed_toks, &allowed, &[])
        .expect("mlx step1");
    let (metal_lps1, metal_c1) = metal_model
        .step_beams_gather_lps(&metal_p1, &seed_toks, &allowed, true)
        .expect("metal step1");
    let max_d1 = mlx_lps1
        .iter()
        .zip(metal_lps1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("[BEAM STEP 1 B={}] max_diff={max_d1:.5}", seed_toks.len());
    assert!(max_d1 < 0.02, "step 1 max_diff={max_d1}");

    // Step 2: intentionally HETEROGENEOUS lengths (mix root len=P with step-1 children len=P+1)
    let mlx_p2 = vec![
        &mlx_c1[0], &mlx_root, &mlx_c1[2], &mlx_c1[3], &mlx_root, &mlx_c1[5],
    ];
    let metal_p2 = vec![
        &metal_c1[0],
        &metal_root,
        &metal_c1[2],
        &metal_c1[3],
        &metal_root,
        &metal_c1[5],
    ];
    let step2_toks: Vec<u32> = allowed.iter().copied().take(6).collect();
    let (mlx_lps2, _mlx_c2) = mlx_model
        .step_beams_gather_lps(&mlx_p2, &step2_toks, &allowed, &[])
        .expect("mlx step2");
    let (metal_lps2, _metal_c2) = metal_model
        .step_beams_gather_lps(&metal_p2, &step2_toks, &allowed, true)
        .expect("metal step2");
    let max_d2 = mlx_lps2
        .iter()
        .zip(metal_lps2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("[BEAM STEP 2 HETERO B=6] max_diff={max_d2:.5}");
    assert!(max_d2 < 0.02, "hetero step 2 max_diff={max_d2}");

    // 4. Candidate batch scoring with closure parity
    let cands: Vec<Vec<u32>> = ["公园散步", "爬山看日出", "吃火锅", "看电影", "买杯咖啡"]
        .iter()
        .map(|s| vocab.encode(s, false))
        .collect();
    let closure_ids: Vec<u32> = ["。", "，", "？", "！"]
        .iter()
        .filter_map(|s| vocab.encode(s, false).into_iter().next())
        .collect();
    let mlx_scores = mlx_model
        .score_candidates_with_closure(&mlx_cache, &cands, &[], &closure_ids, 0.35)
        .expect("mlx cands");
    let metal_scores = metal_model
        .score_candidates_with_closure(&cands, &closure_ids, 0.35)
        .expect("metal cands");
    let max_cand_diff = mlx_scores
        .iter()
        .zip(metal_scores.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!(
        "[CANDIDATES N={}] max_diff={max_cand_diff:.5} | MLX={mlx_scores:?} | \
         Metal={metal_scores:?}",
        cands.len()
    );
    // Note: MLX `score_candidates_with_closure` computes full-vocab `logsumexp`, whereas native
    // Metal uses SNLM `snlm_log_z` (expected ~0.50 p95 offset matching the SNLM training metric).
    assert!(max_cand_diff < 1.0, "candidate max_diff={max_cand_diff}");
    let mlx_best = mlx_scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i);
    let metal_best = metal_scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i);
    assert_eq!(mlx_best, metal_best, "candidate top-1 ranking mismatch!");

    // 5. Micro-latency comparison with warmup across B=1, 4, 6, 8
    for &b_sz in &[1usize, 4, 6, 8] {
        let mut toks_b = Vec::with_capacity(b_sz);
        for i in 0..b_sz {
            toks_b.push(seed_toks[i % seed_toks.len()]);
        }
        let mlx_pb: Vec<_> = (0..b_sz)
            .map(|i| {
                if i % 2 == 0 {
                    &mlx_c1[i % mlx_c1.len()]
                } else {
                    &mlx_root
                }
            })
            .collect();
        // Warmup 10 rounds
        for _ in 0..10 {
            let _ = mlx_model
                .step_beams_gather_lps(&mlx_pb, &toks_b, &allowed, &[])
                .expect("mlx warm");
            metal_model.reset_beam_pool();
            let mr = metal_model.root_beam_kv();
            let mp = vec![&mr; b_sz];
            let _ = metal_model
                .step_beams_gather_lps(&mp, &toks_b, &allowed, true)
                .expect("metal warm");
        }
        let rounds = 60;
        let t_mlx = Instant::now();
        for _ in 0..rounds {
            let _ = mlx_model
                .step_beams_gather_lps(&mlx_pb, &toks_b, &allowed, &[])
                .expect("mlx bench");
        }
        let mlx_ms = t_mlx.elapsed().as_secs_f64() * 1000.0 / f64::from(rounds);

        let t_metal = Instant::now();
        for _ in 0..rounds {
            metal_model.reset_beam_pool();
            let mr = metal_model.root_beam_kv();
            let mp = vec![&mr; b_sz];
            let _ = metal_model
                .step_beams_gather_lps(&mp, &toks_b, &allowed, true)
                .expect("metal bench");
        }
        let metal_ms = t_metal.elapsed().as_secs_f64() * 1000.0 / f64::from(rounds);
        println!(
            "[STEP BENCH B={b_sz}, K={}] MLX={mlx_ms:.2} ms/step vs NativeMetal={metal_ms:.2} \
             ms/step ({:.2}x speedup!)",
            allowed.len(),
            mlx_ms / metal_ms.max(0.001)
        );
    }
}

#[test]
fn stage2_lora_router_smartpunct_eagle_parity() {
    use std::path::Path;

    use chime_neural::{LoraMountSpec, LoraRouting, SafetensorsReranker};

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_dir = root.join("dist/base_neural");
    if !model_dir.join("model.safetensors").is_file() {
        eprintln!("skipping stage2_parity: dist/base_neural/model.safetensors not present");
        return;
    }

    let mut lora_specs = Vec::new();
    let tech_lora = root.join("dist/packs/tech-developer.imepack/lora.safetensors");
    if tech_lora.is_file() {
        lora_specs.push(LoraMountSpec {
            id: "tech-developer".to_owned(),
            path: tech_lora,
            scale: 0.70,
            routing: LoraRouting::Developer,
        });
    }
    let poetry_lora = root.join("dist/packs/classics-poetry.imepack/lora.safetensors");
    if poetry_lora.is_file() {
        lora_specs.push(LoraMountSpec {
            id: "classics-poetry".to_owned(),
            path: poetry_lora,
            scale: 0.70,
            routing: LoraRouting::Classical,
        });
    }

    let mlx_reranker = SafetensorsReranker::load_dir_mlx_with_loras(&model_dir, &lora_specs)
        .expect("load MLX reranker");
    let metal_reranker =
        SafetensorsReranker::load_dir_native_metal_with_loras(&model_dir, &lora_specs)
            .expect("load Native Metal reranker");
    assert!(metal_reranker.is_native_metal());
    assert_eq!(mlx_reranker.lora_count(), metal_reranker.lora_count());
    assert_eq!(
        mlx_reranker.has_smart_punct(),
        metal_reranker.has_smart_punct()
    );
    assert_eq!(
        mlx_reranker.has_lora_router(),
        metal_reranker.has_lora_router()
    );
    assert_eq!(
        mlx_reranker.has_eagle_ghost(),
        metal_reranker.has_eagle_ghost()
    );

    // 1. LoraRouterHead domain probability parity
    for sample in [
        "今天晚上我们一起去吃火锅吧",
        "床前明月光疑是地上霜举头望明月",
        "我们在 Rust 里面用 tokio 和 Metal 写了一个异步调度器",
    ] {
        let p_mlx = mlx_reranker
            .predict_domain_probs(sample)
            .expect("mlx router");
        let p_metal = metal_reranker
            .predict_domain_probs(sample)
            .expect("metal router");
        let max_d = (0..3)
            .map(|i| (p_mlx[i] - p_metal[i]).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "[LORA ROUTER] '{sample}' MLX={p_mlx:?} vs Metal={p_metal:?} (max_diff={max_d:.6})"
        );
        assert!(
            max_d < 2e-3,
            "LoraRouter parity diff {max_d} for '{sample}'"
        );
    }

    // 2. SmartPunctHead + EagleGhostHead post-commit ghost parity
    for ctx in [
        "你今天晚上有空吗",
        "今天天气真不错我们一起去",
        "这个问题我已经排查清楚了",
        "明天上午九点开会讨论一下",
    ] {
        let g_mlx = mlx_reranker.predict_post_commit_ghost(ctx, true, true);
        let g_metal = metal_reranker.predict_post_commit_ghost(ctx, true, true);
        let p_mlx = mlx_reranker.predict_post_commit_ghost(ctx, false, true);
        let p_metal = metal_reranker.predict_post_commit_ghost(ctx, false, true);
        let e_mlx = mlx_reranker.predict_post_commit_ghost(ctx, true, false);
        let e_metal = metal_reranker.predict_post_commit_ghost(ctx, true, false);
        println!(
            "[GHOST] '{ctx}' | punct: MLX={p_mlx:?} vs Metal={p_metal:?} | eagle: MLX={e_mlx:?} \
             vs Metal={e_metal:?} | combined: MLX={g_mlx:?} vs Metal={g_metal:?}"
        );
        assert_eq!(p_mlx, p_metal, "SmartPunct mismatch on '{ctx}'");
        assert_eq!(e_mlx, e_metal, "EagleGhost mismatch on '{ctx}'");
        assert_eq!(g_mlx, g_metal, "Combined ghost mismatch on '{ctx}'");
    }

    // 3. Multi-LoRA numerical parity with active scales on real `.imepack` weights!
    if !lora_specs.is_empty() {
        let cfg: ModelConfig =
            serde_json::from_slice(&std::fs::read(model_dir.join("config.json")).unwrap()).unwrap();
        let tokens: Vec<String> =
            serde_json::from_slice(&std::fs::read(model_dir.join("vocab.json")).unwrap()).unwrap();
        let vocab = CompactVocab::from_tokens(&tokens);

        let mut mlx_m = MlxTransformer::load_safetensors_dir(&cfg, &model_dir).unwrap();
        let mut metal_m = MetalBi12lModel::load_dir(&model_dir).unwrap();
        for spec in &lora_specs {
            mlx_m.mount_lora_safetensors(spec).unwrap();
            metal_m
                .mount_lora_safetensors(&spec.id, &spec.path)
                .unwrap();
        }
        let prefix = vocab.encode("。我们在 Rust 里面优化", true);
        let scales: Vec<f32> = if lora_specs.len() >= 2 {
            vec![0.65, 0.0]
        } else {
            vec![0.65]
        };
        let mut mlx_cache = MlxPrefixCache::new();
        mlx_m
            .ensure_prefix_cached_with_scales(&prefix, &scales, &mut mlx_cache)
            .unwrap();
        metal_m
            .ensure_prefix_cached_with_scales(&prefix, &scales)
            .unwrap();

        let mlx_lps = mlx_cache.next_token_log_probs();
        let metal_lps = metal_m.next_token_log_probs();
        let mut max_diff = 0.0_f32;
        for (&a, &b) in mlx_lps.iter().zip(metal_lps.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        let mlx_top1 = mlx_lps
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        let metal_top1 = metal_lps
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        println!(
            "[MULTI-LORA PREFILL scales={scales:?}] max_diff={max_diff:.5} top1 MLX={mlx_top1} \
             ({:?}) vs Metal={metal_top1} ({:?})",
            tokens.get(mlx_top1),
            tokens.get(metal_top1)
        );
        assert_eq!(mlx_top1, metal_top1, "Multi-LoRA prefill top1 mismatch");
        assert!(max_diff < 0.03, "Multi-LoRA prefill max_diff={max_diff}");

        // Also test beam step with active Multi-LoRA!
        let mlx_root = mlx_cache.to_beam_kv();
        let metal_root = metal_m.root_beam_kv();
        let step_toks = vec![u32::try_from(mlx_top1).unwrap(); 4];
        let allowed = vec![100u32, 200, 300, 500, 1000, 2000, 3579, 5000];
        let (mlx_blps, _) = mlx_m
            .step_beams_gather_lps(&[&mlx_root; 4], &step_toks, &allowed, &scales)
            .unwrap();
        let (metal_blps, _) = metal_m
            .step_beams_gather_lps_with_scales(
                &[&metal_root; 4],
                &step_toks,
                &allowed,
                &scales,
                true,
            )
            .unwrap();
        let mut b_max = 0.0_f32;
        for (&a, &b) in mlx_blps.iter().zip(metal_blps.iter()) {
            b_max = b_max.max((a - b).abs());
        }
        println!("[MULTI-LORA BEAM B=4 scales={scales:?}] max_diff={b_max:.5}");
        assert!(b_max < 0.03, "Multi-LoRA beam max_diff={b_max}");

        // 4. Verify idle `trim_memory()` releases KV/scratch pools and seamlessly reallocates!
        metal_m.trim_memory();
        metal_m
            .ensure_prefix_cached_with_scales(&prefix, &scales)
            .unwrap();
        let after_lps = metal_m.next_token_log_probs();
        let after_top1 = after_lps
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(after_top1, mlx_top1, "post-trim_memory top1 mismatch");
    }
}
