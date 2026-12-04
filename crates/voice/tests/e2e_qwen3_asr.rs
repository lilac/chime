//! End-to-end and protocol tests for `chime-voice`.

// Needs a compute engine (`mlx` or `candle`); compiled out of backend-free builds.
#![cfg(any(chime_mlx, feature = "candle"))]
#![allow(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]

use std::{path::Path, time::Instant};

use chime_voice::{
    Qwen3AsrEngine, SAMPLE_RATE, StreamCache, VoiceCoordinator, VoiceOutputStyle, VoiceState,
};

fn read_pcm16_wav(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_default();
    if bytes.len() <= 44 {
        return Vec::new();
    }
    // Locate the `data` chunk cleanly even when ffmpeg inserts metadata sub-chunks.
    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]) as usize;
        let payload_start = off + 8;
        let payload_end = payload_start.saturating_add(sz).min(bytes.len());
        if id == b"data" {
            return bytes[payload_start..payload_end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
                .collect();
        }
        off = payload_end;
    }
    Vec::new()
}

#[test]
fn coordinator_rejects_missing_model_pack_cleanly() {
    let coord = VoiceCoordinator::new();
    let err = coord.start_session(chime_voice::StartSessionRequest {
        executable_path: Path::new("/nonexistent/Chime").to_path_buf(),
        model_dir: Path::new("/nonexistent/model").to_path_buf(),
        system_prompt: String::new(),
        prev_commit: String::new(),
        live_preview: true,
        max_record_secs: 60,
        output_style: VoiceOutputStyle::LightClean,
    });
    assert!(err.is_err());
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
#[ignore = "requires local quantized Qwen3-ASR pack (CHIME_VOICE_PACK_DIR + CHIME_VOICE_WAV_DIR)"]
#[allow(clippy::too_many_lines)]
fn e2e_qwen3_asr_matches_python_reference() {
    let pack_dir = std::env::var("CHIME_VOICE_PACK_DIR")
        .unwrap_or_else(|_| "/tmp/chime-voice-p0/pack_a4e8d4".to_string());
    let wav_dir = std::env::var("CHIME_VOICE_WAV_DIR")
        .unwrap_or_else(|_| "/tmp/chime-voice-p0/wavs".to_string());

    let t0 = Instant::now();
    let engine = Qwen3AsrEngine::load_from_dir(Path::new(&pack_dir));
    assert!(engine.is_ok(), "load failed: {engine:?}");
    let Ok(engine) = engine else {
        return;
    };
    let load_ms = t0.elapsed().as_millis();
    println!("Rust MLX Qwen3-ASR loaded in {load_ms} ms");

    let cases = [
        ("zh_daily.wav", "", "产品评审会"),
        (
            "mix_dev2.wav",
            "Pull Request, main, cargo test, swift build",
            "Pull Request",
        ),
        ("mix_ai.wav", "Qwen3-ASR, Apple Silicon", "Apple Silicon"),
        ("zh_long.wav", "", "隐私安全"),
    ];

    for (file, prompt, must_contain) in cases {
        let wav_path = Path::new(&wav_dir).join(file);
        let pcm = read_pcm16_wav(&wav_path);
        assert!(!pcm.is_empty(), "empty wav: {}", wav_path.display());
        #[allow(clippy::cast_precision_loss)]
        let dur_s = pcm.len() as f64 / SAMPLE_RATE as f64;
        let ti = Instant::now();
        let text = engine.transcribe(&pcm, prompt, 256);
        assert!(text.is_ok(), "transcribe failed: {text:?}");
        let Ok(text) = text else {
            return;
        };
        let elapsed_ms = ti.elapsed().as_secs_f64() * 1000.0;
        let rtf = (elapsed_ms / 1000.0) / dur_s;
        println!("[{file:12}] dur={dur_s:.1}s rust_mlx={elapsed_ms:.1}ms RTF={rtf:.4} | {text}");
        assert!(
            text.contains(must_contain),
            "expected `{must_contain}` in `{text}`"
        );
    }

    // Simulated live streaming benchmark on 15.5 s of `zh_long.wav` (fed every 0.5 s) + final
    // flush.
    let long_pcm = read_pcm16_wav(&Path::new(&wav_dir).join("zh_long.wav"));
    let slice_end = long_pcm.len().min(SAMPLE_RATE * 15);
    let mut cache = StreamCache::default();
    let mut cached_ticks_ms = Vec::new();
    let mut step_samples = SAMPLE_RATE * 2;
    while step_samples <= slice_end {
        let t_tick = Instant::now();
        let tick_res =
            engine.transcribe_streaming(&long_pcm[..step_samples], "", 160, &mut cache, false);
        assert!(tick_res.is_ok(), "streaming tick failed: {tick_res:?}");
        cached_ticks_ms.push(t_tick.elapsed().as_secs_f64() * 1000.0);
        step_samples += SAMPLE_RATE / 2;
    }
    let mut final_pcm = long_pcm[..slice_end].to_vec();
    final_pcm.resize(final_pcm.len() + SAMPLE_RATE / 5, 0.0);

    let t_flush = Instant::now();
    let streamed_res = engine.transcribe_streaming(&final_pcm, "", 384, &mut cache, true);
    assert!(
        streamed_res.is_ok(),
        "streaming final flush failed: {streamed_res:?}"
    );
    let Ok(streamed_final) = streamed_res else {
        return;
    };
    let flush_ms = t_flush.elapsed().as_secs_f64() * 1000.0;

    let t_cold = Instant::now();
    let cold_res = engine.transcribe(&final_pcm, "", 384);
    assert!(cold_res.is_ok(), "cold final failed: {cold_res:?}");
    let Ok(cold_final) = cold_res else {
        return;
    };
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let tail_ticks: Vec<f64> = cached_ticks_ms.iter().copied().skip(12).collect();
    #[allow(clippy::cast_precision_loss)]
    let tail_mean_ms = if tail_ticks.is_empty() {
        0.0
    } else {
        tail_ticks.iter().sum::<f64>() / tail_ticks.len() as f64
    };
    println!(
        "[STREAM 15s] tail_preview_mean={tail_mean_ms:.1}ms cached_flush={flush_ms:.1}ms \
         cold_flush={cold_ms:.1}ms (speedup={:.2}x)",
        cold_ms / flush_ms.max(0.1)
    );
    println!("  streamed: {streamed_final}");
    println!("  cold:     {cold_final}");
    assert_eq!(
        streamed_final, cold_final,
        "streaming final must match cold"
    );

    if engine.supports_deliver_mode() {
        engine.warmup();
        let deliver_cases = [
            (
                "mode: deliver",
                "比如说，如果。假设我们不想去吃饭，那该怎么办？",
                "[APPEND]假设我们不想去吃饭，那该怎么办？",
            ),
            (
                "mode: deliver",
                "其实你从整句的角度来讲。从书面表达的角度来讲，他们已经没有存在的必要了。",
                "[APPEND]其实从书面表达的角度来讲，他们已经没有存在的必要了。",
            ),
            (
                "mode: deliver\nterms: Fn\nprev: 因为我们在说话的时候是一直摁住F1的。",
                "不对，不是F1，是Fn。",
                "[REWRITE]因为我们在说话的时候是一直摁住Fn的。",
            ),
            (
                "mode: deliver\nprev: 今天先看架构设计。明天下午三点我们把发版脚本测一下。",
                "不对，改成四点吧。",
                "[REWRITE]今天先看架构设计。明天下午四点我们把发版脚本测一下。",
            ),
            (
                "mode: deliver\nprev: 这个方案看起来已经挺完善了。",
                "不对，我觉得边界情况还要再仔细压测一遍。",
                "[APPEND]不对，我觉得边界情况还要再仔细压测一遍。",
            ),
            (
                "mode: deliver\nprev: 明天下午四点开会。",
                "呃……算了没事。",
                "[NOOP]",
            ),
        ];
        for (sys, draft, expected) in deliver_cases {
            let tg = Instant::now();
            let got_greedy = engine
                .deliver_text_greedy(sys, draft, 160)
                .unwrap_or_else(|e| format!("ERR: {e}"));
            let greedy_ms = tg.elapsed().as_secs_f64() * 1000.0;

            let ts = Instant::now();
            let got_spec = engine
                .deliver_text(sys, draft, 160)
                .unwrap_or_else(|e| format!("ERR: {e}"));
            let spec_ms = ts.elapsed().as_secs_f64() * 1000.0;

            println!(
                "[DELIVER greedy={greedy_ms:5.1}ms spec={spec_ms:5.1}ms ({:.2}x)] {got_spec}",
                greedy_ms / spec_ms.max(0.1)
            );
            assert_eq!(
                got_spec, got_greedy,
                "PLD must be 100% bit-exact with greedy!"
            );
            assert_eq!(got_spec, expected, "deliver mismatch for draft={draft}");
        }
        // Long-utterance PLD speedup benchmark (163-char spontaneous dictation).
        let long_draft = "在提升每一个特定字体的问题的时候，我觉得。这个代码需要写的非常小心，\
                          结构要非常的好，呃，最好是它就是一个一个小的building \
                          block，然后在各个。字体的配置文件里面去引用对应的building \
                          block，对，呃，这样的话就，呃，使得整个系统非常的。具有可扩展性，呃，\
                          同时又不是，呃，就是很多if \
                          else，甚至，呃，在这个代码里面还需要去了解。当下正在做哪一个字体。";
        let tg = Instant::now();
        let long_greedy = engine
            .deliver_text_greedy("mode: deliver", long_draft, 384)
            .unwrap_or_else(|e| format!("ERR: {e}"));
        let long_greedy_ms = tg.elapsed().as_secs_f64() * 1000.0;
        let ts = Instant::now();
        let long_spec = engine
            .deliver_text("mode: deliver", long_draft, 384)
            .unwrap_or_else(|e| format!("ERR: {e}"));
        let long_spec_ms = ts.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[DELIVER LONG-163 greedy={long_greedy_ms:5.1}ms spec={long_spec_ms:5.1}ms ({:.2}x)] \
             {long_spec}",
            long_greedy_ms / long_spec_ms.max(0.1)
        );
        assert_eq!(long_spec, long_greedy, "long PLD must be 100% bit-exact!");
    }
}

#[test]
#[ignore = "benchmarks Pass 1 speculative flush & Pass 2 wide PLD on local Wave 13 pack + real WAVs"]
#[allow(clippy::too_many_lines)]
fn bench_latency_wave13_bit_exact() {
    let pack_dir = std::env::var("CHIME_VOICE_PACK_DIR")
        .unwrap_or_else(|_| "/tmp/chime_wave13_s2_a4e8d4".to_string());
    let engine = Qwen3AsrEngine::load_from_dir(Path::new(&pack_dir)).expect("load model");
    engine.warmup();
    println!("Loaded pack: {} ({})", engine.model_version(), pack_dir);

    // 1. Pass 2 bit-exactness & latency benchmark (short + medium + 163-char long + 240-char long)
    let pass2_cases = [
        (
            "short_25c",
            "mode: deliver",
            "通过4-bit进行training可以吗？",
        ),
        (
            "med_55c",
            "mode: deliver",
            "我发现现在这版真的感觉还是非常不错的，无论是效率上面还是结果上面，\
             可能唯一需要提升的就是latency。",
        ),
        (
            "long_163c",
            "mode: deliver",
            "在提升每一个特定字体的问题的时候，我觉得。这个代码需要写的非常小心，结构要非常的好，\
             呃，最好是它就是一个一个小的building \
             block，然后在各个。字体的配置文件里面去引用对应的building \
             block，对，呃，这样的话就，呃，使得整个系统非常的。具有可扩展性，呃，同时又不是，呃，\
             就是很多if else，甚至，呃，在这个代码里面还需要去了解。当下正在做哪一个字体。",
        ),
        (
            "rewrite_2s",
            "mode: deliver\nprev: 今天先看架构设计。明天下午三点我们把发版脚本测一下。",
            "不对，改成四点吧。",
        ),
        (
            "fr424_ml",
            "mode: deliver\nterms: ML, Colab, Collab",
            "第二句我可能把ML说成L M。",
        ),
        (
            "fr411_a100",
            "mode: deliver\nterms: A100",
            "a一百如果要进行训练，那还用得着这个吗？",
        ),
        (
            "fr445_qa",
            "mode: deliver\nterms: 几多",
            "此次训练预计多久结束？然后在队列里还有哪些东西要做？",
        ),
    ];
    for (name, sys, draft) in pass2_cases {
        let tg = Instant::now();
        let greedy = engine.deliver_text_greedy(sys, draft, 384).expect("greedy");
        let g_ms = tg.elapsed().as_secs_f64() * 1000.0;

        let ts = Instant::now();
        let spec = engine.deliver_text(sys, draft, 384).expect("spec");
        let s_ms = ts.elapsed().as_secs_f64() * 1000.0;

        println!(
            "[PASS2 {name:10}] greedy={g_ms:6.1}ms  pld_wide={s_ms:5.1}ms  speedup={:.2}x | {spec}",
            g_ms / s_ms.max(0.1)
        );
        assert_eq!(spec, greedy, "Pass 2 PLD MUST be 100% bit-exact ({name})!");
    }

    // 2. Pass 1 streaming speculative final-flush benchmark on real recorded WAVs (if provided)
    if let Ok(wav_list) = std::env::var("CHIME_BENCH_WAVS") {
        for raw_path in wav_list.split(':').filter(|s| !s.is_empty()) {
            let p = Path::new(raw_path);
            let pcm = read_pcm16_wav(p);
            if pcm.is_empty() {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let dur_s = pcm.len() as f64 / SAMPLE_RATE as f64;
            let mut cache = StreamCache::default();
            // Simulate live streaming previews every 0.5 s up to (dur - 0.25 s).
            let pre_end = pcm.len().saturating_sub(SAMPLE_RATE / 4);
            let mut cursor = (SAMPLE_RATE / 2).min(pre_end);
            while cursor <= pre_end && cursor > 0 {
                let _ = engine
                    .transcribe_streaming(&pcm[..cursor], "", 160, &mut cache, false)
                    .expect("preview");
                if cursor == pre_end {
                    break;
                }
                cursor = (cursor + SAMPLE_RATE / 2).min(pre_end);
            }
            let mut final_pcm = pcm.clone();
            final_pcm.resize(final_pcm.len() + SAMPLE_RATE / 5, 0.0);

            let t_flush = Instant::now();
            let streamed = engine
                .transcribe_streaming(&final_pcm, "", 384, &mut cache, true)
                .expect("streamed final");
            let flush_ms = t_flush.elapsed().as_secs_f64() * 1000.0;

            let t_cold = Instant::now();
            let cold = engine.transcribe(&final_pcm, "", 384).expect("cold final");
            let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

            println!(
                "[PASS1 {:20} dur={dur_s:4.1}s] cold={cold_ms:6.1}ms  \
                 warm_spec_flush={flush_ms:5.1}ms  speedup={:.2}x  exact={}",
                p.file_name().and_then(|n| n.to_str()).unwrap_or(raw_path),
                cold_ms / flush_ms.max(0.1),
                streamed == cold
            );
            println!("  warm: {streamed}");
            println!("  cold: {cold}");
            if dur_s <= 8.0 && std::env::var("CHIME_SKIP_EXACT_ASSERT").is_err() {
                assert_eq!(
                    streamed, cold,
                    "Pass 1 short warm speculative flush mismatch!"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires local quantized BidirEditTagger MLX bundle (`CHIME_VOICE_EDIT_TAGGER_DIR`)"]
fn gate5_edit_tagger_blood_test() {
    use chime_voice::{BidirEditTagger, EditTagDecision};

    let dir = std::env::var("CHIME_VOICE_EDIT_TAGGER_DIR")
        .expect("set CHIME_VOICE_EDIT_TAGGER_DIR to local 4-bit MLX edit_tagger bundle");
    let t_load = Instant::now();
    let tagger = BidirEditTagger::load_from_dir(Path::new(&dir)).expect("load BidirEditTagger");
    println!(
        "Loaded BidirEditTagger from {dir} in {:.1}ms",
        t_load.elapsed().as_secs_f64() * 1000.0
    );

    let cases: &[(&str, &str, &[&str], bool)] = &[
        (
            "fr445_qa",
            "此次训练预计多久结束？然后在队列里还有哪些东西要做？",
            &["几多"],
            false,
        ),
        (
            "fr446_debug",
            "你再看一下debug，我不是这么说的。",
            &["debug"],
            false,
        ),
        (
            "fr411_a100",
            "a一百如果要进行训练，那还用得着这个吗？",
            &["A100", "GPU"],
            false,
        ),
        (
            "fr447_a100",
            "因为为什么这些图你不直接在A1一百上面出呢？",
            &["出了", "是要", "A100", "AI"],
            false,
        ),
        (
            "fr424_ml",
            "第二句我可能把ML说成L M。",
            &["ML", "Colab", "Collab"],
            false,
        ),
        (
            "fr420_skill",
            "更新到 L M Training 的 skill 里面。",
            &["ML Training", "Skill", "Colab"],
            false,
        ),
        (
            "fr444_pm",
            "你以前有post mortem没有写到clade里面而只是写到你自己的那个目录下面的吗？\
             检查一下把该放上去的都放上去。",
            &["clade", "postmortem", "Cloud", "climate"],
            false,
        ),
        ("fr176_short", "大样。", &["大样"], false),
        ("fr460_short_num", "五十。", &["A100", "GPU"], true),
        ("fr461_short_hi", "你好。", &["A100", "Colab"], true),
        ("fr465_short_lat", "耗时。", &["GPU", "MLX"], true),
        ("fr471_halluc", "就出现了一次这种呃幻觉。", &["A100"], true),
        (
            "fr52_filler",
            "让GPU能够，呃，去干那些，有高价值的事情。",
            &["GPU"],
            false,
        ),
        (
            "long_163c",
            "在提升每一个特定字体的问题的时候，我觉得。这个代码需要写的非常小心，结构要非常的好，\
             呃，最好是它就是一个一个小的building \
             block，然后在各个。字体的配置文件里面去引用对应的building \
             block，对，呃，这样的话就，呃，使得整个系统非常的。具有可扩展性，呃，同时又不是，呃，\
             就是很多if else，甚至，呃，在这个代码里面还需要去了解。当下正在做哪一个字体。",
            &["building block"],
            false,
        ),
        ("fr_abort", "呃，算了。", &["A100"], false),
        ("fr_rewrite", "不对，改成四点吧。", &["A100"], true),
    ];

    let mut total_ms = 0.0;
    let mut failures: Vec<String> = Vec::new();
    for &(name, draft, ents_raw, has_prev) in cases {
        let ents: Vec<String> = ents_raw.iter().map(|s| (*s).to_string()).collect();
        let t0 = Instant::now();
        let decision = tagger
            .edit_draft(draft, &ents, has_prev)
            .expect("edit_draft");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_ms += ms;
        let label = match &decision {
            EditTagDecision::Append(s) => format!("[APPEND] {s}"),
            EditTagDecision::AbortNoop => "[NOOP]".to_string(),
            EditTagDecision::RewritePrev => "[REWRITE_PREV]".to_string(),
        };
        println!("[EDIT_TAG {name:15}] {ms:5.1}ms | {label}");

        let ok = match (name, &decision) {
            ("fr445_qa", EditTagDecision::Append(s)) => {
                s.contains("预计多久结束") && !s.contains("2024") && s.contains("然后在队列里")
            }
            ("fr446_debug", EditTagDecision::Append(s)) => {
                s.contains("debug") && s.contains("我不是这么说的")
            }
            ("fr411_a100", EditTagDecision::Append(s)) => {
                s.contains("A100") && s.contains("用得着这个吗")
            }
            ("fr447_a100", EditTagDecision::Append(s)) => {
                s.contains("A100") && s.contains("上面出呢")
            }
            ("fr424_ml", EditTagDecision::Append(s)) => {
                s.contains("把ML说成")
                    && !s.contains("把ML说成ML")
                    && s.contains('L')
                    && s.contains('M')
                    && !s.contains("Colab")
            }
            ("fr420_skill", EditTagDecision::Append(s)) => {
                s.contains("ML Training") && s.contains("skill")
            }
            ("fr444_pm", EditTagDecision::Append(s)) => {
                s.to_lowercase().contains("postmortem")
                    && s.to_lowercase().contains("clade")
                    && !s.to_lowercase().contains("postmortem目录")
                    && s.contains("放上去")
            }
            ("fr176_short", EditTagDecision::Append(s)) => s.contains("大样"),
            ("fr460_short_num", EditTagDecision::Append(s)) => s.contains("五十"),
            ("fr461_short_hi", EditTagDecision::Append(s)) => s.contains("你好"),
            ("fr465_short_lat", EditTagDecision::Append(s)) => s.contains("耗时"),
            ("fr471_halluc", EditTagDecision::Append(s)) => !s.contains('呃') && s.contains("幻觉"),
            ("fr52_filler", EditTagDecision::Append(s)) => {
                s.contains("GPU") && !s.contains('呃') && s.contains("高价值的事情")
            }
            ("long_163c", EditTagDecision::Append(s)) => {
                !s.contains('呃') && !s.contains("，，") && s.contains("哪一个字体")
            }
            ("fr_abort", EditTagDecision::AbortNoop)
            | ("fr_rewrite", EditTagDecision::RewritePrev) => true,
            _ => false,
        };
        if !ok {
            failures.push(format!("{name}: got {label}"));
        }
    }
    println!(
        "Average BidirEditTagger Pass 2 latency: {:.2}ms over {} cases (passed={}/{})",
        total_ms / cases.len() as f64,
        cases.len(),
        cases.len() - failures.len(),
        cases.len()
    );
    assert!(
        failures.is_empty(),
        "Gate-5 BidirEditTagger blood test failed:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
#[ignore = "requires local voice pack, VAD safetensors, and live debug WAVs"]
fn gate5_vad_and_lora_live_wav_bench() {
    use chime_voice::CausalMelVad;

    let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/tchen".to_string());
    let pack_dir = std::env::var("CHIME_VOICE_PACK_DIR").unwrap_or_else(|_| {
        format!("{home}/Library/Application Support/Chime/voice-models/qwen3-asr-0.6b-a4e8d4-g64")
    });
    let vad_path = std::env::var("CHIME_VOICE_VAD_MODEL").unwrap_or_else(|_| {
        "/tmp/chime_vad_v2/voice/vad_causal_mel_83kb_v2/vad_causal_mel_fp16.safetensors".to_string()
    });
    let wav_dir = std::env::var("CHIME_VOICE_WAV_DIR")
        .unwrap_or_else(|_| format!("{home}/Library/Application Support/Chime/voice-debug"));

    let engine = Qwen3AsrEngine::load_from_dir(Path::new(&pack_dir)).expect("load voice pack");
    let vad = Path::new(&vad_path)
        .is_file()
        .then(|| CausalMelVad::load_from_file(Path::new(&vad_path)).expect("load VAD"));

    let mut wavs: Vec<std::path::PathBuf> = std::fs::read_dir(&wav_dir)
        .expect("read wav dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "wav"))
        .collect();
    wavs.sort();
    let tail_wavs = if wavs.len() > 6 {
        &wavs[wavs.len() - 6..]
    } else {
        &wavs[..]
    };

    // Warm up MLX Metal shaders once on the first clip.
    if let Some(first) = tail_wavs.first() {
        let pcm = read_pcm16_wav(first);
        let _ = engine.transcribe(&pcm, "", 128);
    }

    let mut sum_raw_ms = 0.0_f64;
    let mut sum_vad_ms = 0.0_f64;
    let mut exact_matches = 0usize;
    let mut trimmed_count = 0usize;

    println!(
        "=== Gate-5 Live WAV Bench (model={}) ===",
        engine.model_version()
    );
    for wav in tail_wavs {
        let name = wav.file_name().and_then(|s| s.to_str()).unwrap_or("wav");
        let pcm = read_pcm16_wav(wav);
        let t_raw = Instant::now();
        let raw_txt = engine.transcribe(&pcm, "", 256).expect("raw transcribe");
        let raw_ms = t_raw.elapsed().as_secs_f64() * 1000.0;
        sum_raw_ms += raw_ms;

        if let Some(ref v) = vad {
            let preserve_leading = pcm.len() >= SAMPLE_RATE * 8;
            let (trimmed, stats) = v.trim_and_compress_pcm(&pcm, preserve_leading);
            let t_vad = Instant::now();
            let vad_txt = engine
                .transcribe(&trimmed, "", 256)
                .expect("vad transcribe");
            let vad_ms = t_vad.elapsed().as_secs_f64() * 1000.0;
            sum_vad_ms += vad_ms;
            let same = raw_txt.trim() == vad_txt.trim();
            if same {
                exact_matches += 1;
            }
            if stats.applied {
                trimmed_count += 1;
            }
            println!(
                "[LIVE {name}] {}ms->{}ms (lead=-{}ms tail=-{}ms eou={:.2} vad={:.2}ms) | \
                 raw={:.1}ms vs vad={:.1}ms | exact={} | raw=\"{}\" | vad=\"{}\"",
                stats.orig_ms,
                stats.trimmed_ms,
                stats.saved_leading_ms,
                stats.saved_trailing_ms,
                stats.tail_eou_prob,
                stats.vad_infer_us as f64 / 1000.0,
                raw_ms,
                vad_ms,
                same,
                raw_txt.trim(),
                vad_txt.trim(),
            );
        } else {
            println!("[LIVE {name}] raw={raw_ms:.1}ms | \"{}\"", raw_txt.trim());
        }
    }
    if vad.is_some() && !tail_wavs.is_empty() {
        let n = tail_wavs.len() as f64;
        println!(
            "Summary ({} WAVs, trimmed={}): avg_raw={:.1}ms avg_vad={:.1}ms ({:+.1}%) exact={}/{}",
            tail_wavs.len(),
            trimmed_count,
            sum_raw_ms / n,
            sum_vad_ms / n,
            100.0 * (sum_vad_ms - sum_raw_ms) / sum_raw_ms.max(1e-6),
            exact_matches,
            tail_wavs.len(),
        );
    }
}
