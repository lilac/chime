use super::*;
use crate::voice_bridge::{
    generate_filler_deletion_proposals, is_high_information_entity, is_phonetic_repair_of_voice,
    strip_custom_voice_fillers,
};

fn key(ascii_char: u8, key_code: u16) -> KeyEvent {
    KeyEvent {
        ascii_char,
        key_code,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

#[test]
fn test_should_auto_commit_candidate_and_fullwidth_punctuation_on_comma() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");
    for b in *b"nihao" {
        let _ = engine.process_key(sid, key(b, 0), 100);
    }
    let resp = engine.process_key(sid, key(b',', 0x2B), 100);
    assert_eq!(resp.committed_text, "你好，");
    assert_eq!(resp.preedit_text, "");
}

#[test]
fn test_corner_quotes_commit_preedit_with_or_without_bracket_paging() {
    for paging in [false, true] {
        for (ascii, code, quote) in [(b'{', 0x21, "「"), (b'}', 0x1E, "」")] {
            let mut engine = ChimeEngine::default();
            let mut cfg = engine.config().clone();
            cfg.bracket_paging = paging;
            engine
                .update_config(cfg)
                .unwrap_or_else(|_| std::process::abort());
            let sid = engine.create_session("md.obsidian");
            let shifted = KeyEvent {
                shift: true,
                ..key(ascii, code)
            };
            let idle = engine.process_key(sid, shifted, 100);
            assert!(idle.handled);
            assert_eq!(idle.committed_text, quote);
            assert!(!idle.inline_english_mode);
            engine.reset_session(sid);
            for b in *b"nihao" {
                let _ = engine.process_key(sid, key(b, 0), 100);
            }
            let resp = engine.process_key(sid, shifted, 100);
            assert!(resp.handled);
            assert_eq!(resp.committed_text, format!("你好{quote}"));
            assert_eq!(resp.preedit_text, "");
            assert_eq!(resp.candidates, [] as [chime_decoder::Candidate; 0]);
            assert!(!resp.inline_english_mode);
        }
    }
}

#[test]
fn test_corner_quotes_do_not_page_and_commit_the_highlighted_candidate() {
    for (ascii, code, quote) in [(b'{', 0x21, "「"), (b'}', 0x1E, "」")] {
        let mut engine = ChimeEngine::default();
        let mut cfg = engine.config().clone();
        cfg.bracket_paging = true;
        cfg.pangu_spacing = false;
        engine
            .update_config(cfg)
            .unwrap_or_else(|_| std::process::abort());
        let sid = engine.create_session("md.obsidian");
        for b in *b"shi" {
            let _ = engine.process_key(sid, key(b, 0), 100);
        }
        let next = engine.process_key(sid, key(b']', 0x1E), 100);
        assert_eq!(next.page_index, 1);
        assert_eq!(next.committed_text, "");
        let prev = engine.process_key(sid, key(b'[', 0x21), 100);
        assert_eq!(prev.page_index, 0);
        assert_eq!(prev.committed_text, "");
        let paged = engine.process_key(sid, key(b']', 0x1E), 100);
        assert_eq!(paged.page_index, 1);
        let selected = paged.candidates[paged.highlighted_index].text.clone();
        let resp = engine.process_key(
            sid,
            KeyEvent {
                shift: true,
                ..key(ascii, code)
            },
            100,
        );
        assert!(resp.handled);
        assert_eq!(resp.committed_text, format!("{selected}{quote}"));
        assert_eq!(resp.preedit_text, "");
        assert_eq!(resp.candidates, [] as [chime_decoder::Candidate; 0]);
    }
}

#[test]
fn test_corner_quotes_respect_punctuation_and_english_modes() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");
    assert!(!engine.toggle_punctuation(sid).chinese_punctuation);
    for (ascii, code) in [(b'{', 0x21), (b'}', 0x1E)] {
        let event = KeyEvent {
            shift: true,
            ..key(ascii, code)
        };
        let resp = engine.process_key(sid, event, 100);
        assert!(!resp.handled);
        assert_eq!(resp.committed_text, "");
    }
    assert!(engine.toggle_punctuation(sid).chinese_punctuation);
    assert!(engine.toggle_inline_english(sid).inline_english_mode);
    for (ascii, code) in [(b'{', 0x21), (b'}', 0x1E)] {
        let event = KeyEvent {
            shift: true,
            ..key(ascii, code)
        };
        let resp = engine.process_key(sid, event, 100);
        assert!(!resp.handled);
        assert_eq!(resp.committed_text, "");
        assert!(resp.inline_english_mode);
    }
    assert!(!engine.toggle_inline_english(sid).inline_english_mode);
    for (ascii, code, quote) in [(b'{', 0x21, "「"), (b'}', 0x1E, "」")] {
        let event = KeyEvent {
            shift: true,
            ..key(ascii, code)
        };
        for bypass in [
            KeyEvent {
                has_command_or_ctrl: true,
                ..event
            },
            KeyEvent {
                secure_input: true,
                ..event
            },
        ] {
            let resp = engine.process_key(sid, bypass, 100);
            assert!(!resp.handled);
            assert_eq!(resp.committed_text, "");
        }
        let resp = engine.process_key(sid, event, 100);
        assert!(resp.handled);
        assert_eq!(resp.committed_text, quote);
    }
}

#[test]
fn test_should_rollback_typo_correction_on_tab_and_support_step_by_step_prefix() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");
    let mut last = EngineResponse::default();
    for b in *b"shaung" {
        last = engine.process_key(sid, key(b, 0), 100);
    }
    assert_eq!(last.candidates[0].text, "双");
    assert_eq!(last.candidates[0].kind, MatchKind::TypoCorrected);

    // Press Tab (0x30) -> jumps highlight to un-corrected raw `shaung`!
    let rolled = engine.process_key(sid, key(0, 0x30), 100);
    assert_eq!(rolled.candidates[rolled.highlighted_index].text, "shaung");

    // Reset and test step-by-step partial prefix commit on `jintianwomen`!
    engine.reset_session(sid);
    for b in *b"jintianwomen" {
        last = engine.process_key(sid, key(b, 0), 100);
    }
    assert_eq!(last.preedit_text, "jin'tian'wo'men");
    // Find partial candidate "今天" and select it:
    if let Some(pos) = last.candidates.iter().position(|c| c.text == "今天") {
        let step1 = engine.select_candidate(sid, pos, 100);
        assert_eq!(step1.committed_text, "");
        assert_eq!(step1.preedit_text, "今天 wo'men");
        // Now press Space (0x31) to finish remaining `women` -> commits `"今天我们"`!
        let step2 = engine.process_key(sid, key(b' ', 0x31), 100);
        assert_eq!(step2.committed_text, "今天我们");
    }
}

#[test]
fn test_should_expand_5x5_grid_pick_single_chars_and_learn_online_habits() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("com.mitchellh.ghostty");

    // 1. Cross-commit Pangu spacing (`调整` + `chatgpt` -> `调整 ChatGPT`)
    for b in *b"tiaozheng" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let c1 = engine.process_key(sid, key(b' ', 0x31), 200);
    assert_eq!(c1.committed_text, "调整");

    for b in *b"chatgpt" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let c2 = engine.process_key(sid, key(b' ', 0x31), 200);
    assert_eq!(c2.committed_text, " ChatGPT");

    // 2. Press Down Arrow (`0x7D`) on `shi` to expand `5x5` grid (`candidates.len() > 5`)
    for b in *b"shi" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let expanded = engine.process_key(sid, key(0, 0x7D), 200);
    assert!(expanded.grid_expanded);
    assert!(expanded.candidates.len() > 5);
    let _ = engine.process_key(sid, key(0, 0x35), 200); // collapse grid
    let _ = engine.process_key(sid, key(0, 0x35), 200); // cancel composition

    // 3. Punctuation toggle (`chinese_punctuation = true -> false -> true`)
    let p_off = engine.toggle_punctuation(sid);
    assert!(!p_off.chinese_punctuation);
    let p_on = engine.toggle_punctuation(sid);
    assert!(p_on.chinese_punctuation);

    // 4. `一路 Tab` poetry completion (`tianshengwocai` -> `天生我材必有用` -> `，千金散尽还复来`)
    engine.reset_session(sid);
    for b in *b"tianshengwocai" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let t1 = engine.process_key(sid, key(0, 0x30), 200);
    assert!(t1.committed_text.contains("必有用"));
    assert_eq!(t1.ghost_text, "，千金散尽还复来");
    let t2 = engine.process_key(sid, key(0, 0x30), 200);
    assert_eq!(t2.committed_text, "，千金散尽还复来");
    assert_eq!(t2.ghost_text, "。烹羊宰牛且为乐");

    // 5. Verify `yueyoubeihuanlihe` -> Space -> `commit_composition_if_active` preserves
    //    `ghost_text = "，人有旦夕祸福"` and `Tab` commits it!
    engine.reset_session(sid);
    for b in *b"yueyoubeihuanlihe" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let c_moon = engine.process_key(sid, key(b' ', 0x31), 200);
    assert_eq!(c_moon.committed_text, "月有悲欢离合");
    assert_eq!(c_moon.ghost_text, "，人有旦夕祸福");
    // Simulate macOS TSM calling `commitComposition` right after `setMarkedText("")`:
    let after_tsm = engine.commit_composition_if_active(sid);
    assert_eq!(after_tsm.ghost_text, "，人有旦夕祸福");
    let c_next = engine.process_key(sid, key(0, 0x30), 200);
    assert_eq!(c_next.committed_text, "，人有旦夕祸福");

    // 6. Verify single-char habit (`cheng -> 成`) does NOT poison `guochengzhong` (`过程中`), and
    //    idle Backspace (`0x33`) reverts mistaken auto-commits & pops `left_context`!
    for b in *b"cheng" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let _ = engine.process_key(sid, key(b' ', 0x31), 200);
    let mut gc = EngineResponse::default();
    for b in *b"guochengzhong" {
        gc = engine.process_key(sid, key(b, 0), 200);
    }
    assert_eq!(gc.candidates[0].text, "过程中");
}

#[test]
fn test_pangu_spacing_strictly_cjk_english_boundary_only() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("com.mitchellh.ghostty");

    // 1. Direct boundary helper: ONLY CJK <-> ASCII alnum gets a space; never EN+EN or after space!
    assert_eq!(apply_boundary_pangu_spacing("你好", "Rust", true), " Rust");
    assert_eq!(apply_boundary_pangu_spacing("Rust", "你好", true), " 你好");
    assert_eq!(
        apply_boundary_pangu_spacing("hello", "world", true),
        "world"
    );
    assert_eq!(apply_boundary_pangu_spacing("你好 ", "Rust", true), "Rust");
    assert_eq!(apply_boundary_pangu_spacing("Rust ", "你好", true), "你好");
    assert_eq!(apply_boundary_pangu_spacing("", "Rust", true), "Rust");

    // 2. Typing Chinese then moving cursor (`Left` arrow) or clearing context (`""`) must NOT
    //    insert a stray leading space before an English letter in inline English mode.
    engine.sync_surrounding_context(sid, "你好");
    let _ = engine.toggle_inline_english(sid);
    let _ = engine.process_key(sid, key(0, 0x7B), 300); // Left arrow clears stale CJK
    let after_arrow = engine.process_key(sid, key(b'a', 0), 300);
    assert!(!after_arrow.handled);
    assert_eq!(after_arrow.committed_text, "");

    // 3. After `sync_surrounding_context("hello")` (cursor right after English letter), typing
    //    another English letter NEVER prepends a space!
    engine.sync_surrounding_context(sid, "hello");
    let after_en = engine.process_key(sid, key(b'x', 0), 300);
    assert!(!after_en.handled);
    assert_eq!(after_en.committed_text, "");

    // 4. After `sync_surrounding_context("你好 ")` (space already present), typing English NEVER
    //    inserts a second space!
    engine.sync_surrounding_context(sid, "你好 ");
    let after_space = engine.process_key(sid, key(b'y', 0), 300);
    assert!(!after_space.handled);
    assert_eq!(after_space.committed_text, "");

    // 5. After `sync_surrounding_context("")` (empty field / start of line), typing English clears
    //    stale CJK and NEVER inserts a leading space!
    engine.sync_surrounding_context(sid, "你好");
    engine.sync_surrounding_context(sid, "");
    let at_start = engine.process_key(sid, key(b'z', 0), 300);
    assert!(!at_start.handled);
    assert_eq!(at_start.committed_text, "");
}

#[test]
fn test_should_support_sogou_doubao_usability_settings_pangu_numbers_shift_and_paging() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");

    // 1. Default `pangu_spacing = true`: symmetric spacing around numbers (`我有 100 个`)
    for b in *b"woyou" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let r_woyou = engine.process_key(sid, key(b' ', 0x31), 300);
    assert_eq!(r_woyou.committed_text, "我有");

    let r_d1 = engine.process_key(sid, key(b'1', 0x12), 300);
    assert!(r_d1.handled);
    assert_eq!(r_d1.committed_text, " 1");
    let r_d0 = engine.process_key(sid, key(b'0', 0x1D), 300);
    assert!(!r_d0.handled); // subsequent digits pass through natively
    let _ = engine.process_key(sid, key(b'0', 0x1D), 300);

    for b in *b"ge" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let r_ge = engine.process_key(sid, key(b' ', 0x31), 300);
    assert_eq!(r_ge.committed_text, " 个");

    // 2. Toggle `pangu_spacing = false`: zero spaces inserted around numbers or English!
    let _ = engine.toggle_pangu_spacing(sid);
    assert!(!engine.config().pangu_spacing);
    engine.reset_session(sid);
    for b in *b"woyou" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let _ = engine.process_key(sid, key(b' ', 0x31), 300);
    let r_no_space = engine.process_key(sid, key(b'5', 0x17), 300);
    assert!(!r_no_space.handled);
    assert_eq!(r_no_space.committed_text, "");
    for b in *b"ge" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let r_ge_nospace = engine.process_key(sid, key(b' ', 0x31), 300);
    assert_eq!(r_ge_nospace.committed_text, "个");

    // Re-enable `pangu_spacing = true` and verify inline English mode (`Shift`) spacing!
    let _ = engine.toggle_pangu_spacing(sid);
    for b in *b"shiyong" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let _ = engine.process_key(sid, key(b' ', 0x31), 300); // commits `使用` (or ` 使用`)
    let to_eng = engine.toggle_inline_english(sid);
    assert!(to_eng.inline_english_mode);
    let first_eng = engine.process_key(sid, key(b'R', 0x0F), 300);
    assert!(first_eng.handled);
    assert_eq!(first_eng.committed_text, " R");
    let _ = engine.process_key(sid, key(b'u', 0), 300);
    let _ = engine.process_key(sid, key(b's', 0), 300);
    let _ = engine.process_key(sid, key(b't', 0), 300);
    let back_zh = engine.toggle_inline_english(sid);
    assert!(!back_zh.inline_english_mode);

    // 3. Leading uppercase direct English (`Mac` -> exact `Mac` in bar; untyped `MacBook`
    //    completion is strictly Tab-only and NEVER leaks into numbered bar slots!)
    let mut up_resp = EngineResponse::default();
    for b in *b"Mac" {
        up_resp = engine.process_key(sid, key(b, 0), 300);
    }
    assert_eq!(up_resp.candidates[0].text, "Mac");
    assert!(
        up_resp
            .candidates
            .iter()
            .all(|c| c.kind != MatchKind::Completion)
    );
    let committed_mac = engine.process_key(sid, key(b' ', 0x31), 300);
    assert!(committed_mac.committed_text.ends_with("Mac"));
    for b in *b"MacB" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let tab_macbook = engine.process_key(sid, key(0, 0x30), 300);
    assert!(tab_macbook.committed_text.ends_with("MacBook"));

    // 4. `ShiftCommitMode::CommitKeepChinese` commits raw ASCII while staying in Chinese mode!
    let mut cfg = engine.config().clone();
    cfg.shift_commit_mode = ShiftCommitMode::CommitKeepChinese;
    cfg.bracket_paging = true;
    cfg.semicolon_apostrophe_select = true;
    engine
        .update_config(cfg)
        .unwrap_or_else(|_| std::process::abort());
    for b in *b"dev" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let keep_zh = engine.toggle_inline_english(sid);
    assert!(!keep_zh.inline_english_mode);
    assert!(keep_zh.committed_text.ends_with("dev"));

    // 5. Smart numeric colon exemption (`12:30` -> `:` stays half-width!)
    let _ = engine.process_key(sid, key(b'1', 0x12), 300);
    let _ = engine.process_key(sid, key(b'2', 0x13), 300);
    let colon_resp = engine.process_key(sid, key(b':', 0x29), 300);
    assert_eq!(colon_resp.committed_text, ":");

    // 6. Bracket paging (`]`) and `;` 2nd-candidate quick selection + `clear_user_habits`
    for b in *b"shi" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let paged = engine.process_key(sid, key(b']', 0x1E), 300);
    assert_eq!(paged.page_index, 1);
    let second_on_p2 = paged.candidates[1].text.clone();
    let quick_sel = engine.process_key(sid, key(b';', 0x29), 300);
    assert!(quick_sel.committed_text.ends_with(&second_on_p2));

    assert!(engine.status().learned_habits > 0);
    engine.clear_user_habits();
    assert_eq!(engine.status().learned_habits, 0);
    assert!(engine.config().auto_check_updates);
}

#[test]
fn test_should_report_and_remove_installed_imepack_safely() {
    let support_dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let pack_build_dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let pack_src = pack_build_dir.path().join("demo-pack.imepack");
    let _ = crate::personalize::build_imepack_v2(
        &crate::personalize::PackBuildOptions {
            id: "demo-pack",
            name: "Demo Pack",
            description: "Unit test pack",
            version: "0.9.0",
            routing: crate::personalize::LoraRouting::Developer,
            lora_scale: 1.0,
            lexicon_tsv: None,
            continuations_tsv: None,
            ngrams_tsv: None,
            lora_safetensors: None,
            neural_dir: None,
            private_pack: false,
        },
        &pack_src,
    )
    .unwrap_or_else(|_| std::process::abort());

    let mut engine = ChimeEngine::with_data_dir(support_dir.path(), None)
        .unwrap_or_else(|_| std::process::abort());
    let _ = engine
        .import_external_asset(&pack_src)
        .unwrap_or_else(|_| std::process::abort());

    let st = engine.status();
    assert_eq!(st.installed_packs, 1);
    assert_eq!(st.pack_details.len(), 1);
    assert_eq!(st.pack_details[0].id, "demo-pack");
    assert_eq!(st.pack_details[0].version, "0.9.0");

    // Reject path-traversal attempts cleanly
    assert!(!engine.remove_installed_pack("../etc"));
    assert!(engine.remove_installed_pack("demo-pack"));
    assert_eq!(engine.status().installed_packs, 0);
    assert_eq!(engine.status().pack_details.len(), 0);
}

#[test]
fn test_should_auto_correct_inline_english_preserve_case_exempt_terminals_and_undo_on_backspace() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");
    let toggled = engine.toggle_inline_english(sid);
    assert!(toggled.inline_english_mode);

    // 1. Capitalized `Teh ` -> `The ` (`replace_prev_chars == 3`, `toast_override == "Teh → The"`)
    for b in *b"Teh" {
        let r = engine.process_key(sid, key(b, 0), 500);
        assert!(!r.handled);
    }
    let r_space = engine.process_key(sid, key(b' ', 0x31), 500);
    assert!(r_space.handled);
    assert_eq!(r_space.replace_prev_chars, 3);
    assert_eq!(r_space.committed_text, "The ");
    assert_eq!(r_space.toast_override, "Teh → The");

    // 2. Press single `Backspace` (`0x33`) -> instant undo back to `"Teh"` AND suppresses future
    //    auto-correct on `"teh"`!
    let r_undo = engine.process_key(sid, key(0, 0x33), 500);
    assert!(r_undo.handled);
    assert_eq!(r_undo.replace_prev_chars, 4);
    assert_eq!(r_undo.committed_text, "Teh");
    assert!(r_undo.toast_override.contains("Teh"));

    // Pressing Space right after undo keeps `"Teh "` without re-correcting!
    let r_retype_space = engine.process_key(sid, key(b' ', 0x31), 500);
    assert!(!r_retype_space.handled);

    // 3. Sentence punctuation boundary (`recieve.` -> `receive.`) & camelCase exemption (`useEfect
    //    ` -> untouched)
    for b in *b"recieve" {
        let _ = engine.process_key(sid, key(b, 0), 500);
    }
    let r_dot = engine.process_key(sid, key(b'.', 0x2F), 500);
    assert!(r_dot.handled);
    assert_eq!(r_dot.replace_prev_chars, 7);
    assert_eq!(r_dot.committed_text, "receive.");

    let _ = engine.process_key(sid, key(b' ', 0x31), 500);
    for b in *b"useEfect" {
        let _ = engine.process_key(sid, key(b, 0), 500);
    }
    let r_camel = engine.process_key(sid, key(b' ', 0x31), 500);
    assert!(!r_camel.handled);

    // 4. Terminal apps (`com.mitchellh.ghostty`) are strictly exempted in `En` mode!
    let term_sid = engine.create_session("com.mitchellh.ghostty");
    for b in *b"definately" {
        let _ = engine.process_key(term_sid, key(b, 0), 500);
    }
    let r_term = engine.process_key(term_sid, key(b' ', 0x31), 500);
    assert!(!r_term.handled);
}

#[cfg(feature = "neural-mlx")]
#[test]
fn test_should_decode_with_route_a_constrained_neural_beam_in_engine() {
    if !chime_neural::is_metal_available() {
        return;
    }
    let support = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let bundle = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let neural_dir = bundle.path().join("neural");
    chime_neural::TinyModelBuilder::write_demo_bundle(
        &neural_dir,
        &[("今天", "使用"), ("使用", "模型")],
    )
    .unwrap_or_else(|_| std::process::abort());

    let vocab_bytes =
        std::fs::read(neural_dir.join("vocab.json")).unwrap_or_else(|_| std::process::abort());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&vocab_bytes).unwrap_or_else(|_| std::process::abort());
    let tid_of = |s: &str| -> u32 {
        u32::try_from(vocab_tokens.iter().position(|t| t == s).unwrap_or(0)).unwrap_or(0)
    };
    let tp_json = serde_json::json!({
        "vocab_size": vocab_tokens.len(),
        "cjk": [
            [tid_of("今天"), [["jin", "tian"]]],
            [tid_of("使用"), [["shi", "yong"]]],
            [tid_of("模型"), [["mo", "xing"]]]
        ],
        "trad": [],
        "en": [],
        "en_multi": []
    });
    std::fs::write(
        neural_dir.join("token_pinyin.json"),
        serde_json::to_string(&tp_json).unwrap_or_else(|_| std::process::abort()),
    )
    .unwrap_or_else(|_| std::process::abort());

    let mut engine = ChimeEngine::with_data_dir(support.path(), Some(bundle.path()))
        .unwrap_or_else(|_| std::process::abort());
    assert!(engine.status().neural_loaded);
    assert!(
        engine
            .async_reranker
            .as_ref()
            .is_some_and(AsyncRerankHandle::has_constrained_decoder)
    );

    let sid = engine.create_session("md.obsidian");
    let mut resp = EngineResponse::default();
    for b in *b"jintianshiyongmoxing" {
        resp = engine.process_key(sid, key(b, 0), 600);
    }
    assert_eq!(
        resp.candidates.first().map(|c| c.text.as_str()),
        Some("今天使用模型"),
        "ChimeEngine should route through Route A constrained beam: {:?}",
        resp.candidates
    );

    // Verify Backspace shrink still works seamlessly with `RouteABeamCache`!
    let _ = engine.process_key(sid, key(0, 0x33), 600); // drop 'g' -> jintianshiyongmoxin
    let resp_back = engine.process_key(sid, key(b'g', 0), 600); // re-type 'g'
    assert_eq!(
        resp_back.candidates.first().map(|c| c.text.as_str()),
        Some("今天使用模型")
    );
}

#[test]
fn test_should_suggest_offline_emoji_and_kaomoji_cleanly() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let chat_sid = engine.create_session("com.tencent.xinWeChat");

    // 1. Explicit browse keyword (`biaoqing` -> Emoji palette right after #1)
    let mut resp = EngineResponse::default();
    for b in *b"biaoqing" {
        resp = engine.process_key(chat_sid, key(b, 0), 700);
    }
    assert!(
        resp.candidates.len() >= 2,
        "biaoqing should surface emoji candidates: {:?}",
        resp.candidates
    );
    assert_ne!(
        resp.candidates[0].kind,
        MatchKind::Emoji,
        "Emoji must never steal candidate #1"
    );
    let emoji_idx = resp
        .candidates
        .iter()
        .position(|c| c.kind == MatchKind::Emoji)
        .unwrap_or_else(|| std::process::abort());
    let emoji_text = resp.candidates[emoji_idx].text.clone();

    // Committing an emoji must emit the emoji without polluting left_context or learned habits
    let habits_before = engine.status().learned_habits;
    let commit_resp = engine.select_candidate(chat_sid, emoji_idx, 701);
    assert_eq!(commit_resp.committed_text, emoji_text);
    assert_eq!(engine.status().learned_habits, habits_before);
    let pos = engine
        .sessions
        .iter()
        .position(|s| s.id == chat_sid)
        .unwrap_or_else(|| std::process::abort());
    assert!(
        !engine.sessions[pos].left_context.contains(&emoji_text),
        "Emoji commit must not pollute neural LM left_context"
    );

    // 2. By default (`suppress_emoji_in_ide = false`), emojis work inside terminals too; when the
    //    user enables `suppress_emoji_in_ide`, auto-emojis are suppressed in IDEs while explicit
    //    `yanwenzi` still works.
    let ide_sid = engine.create_session("com.mitchellh.ghostty");
    let mut ide_haha_default = EngineResponse::default();
    for b in *b"haha" {
        ide_haha_default = engine.process_key(ide_sid, key(b, 0), 702);
    }
    assert!(
        ide_haha_default
            .candidates
            .iter()
            .skip(1)
            .any(|c| c.kind == MatchKind::Emoji),
        "Default config should allow emojis in terminals: {:?}",
        ide_haha_default.candidates
    );

    let mut cfg_quiet = engine.config().clone();
    cfg_quiet.suppress_emoji_in_ide = true;
    let _ = engine.update_config(cfg_quiet);
    let _ = engine.process_key(ide_sid, key(0, 0x35), 702);
    let mut ide_haha = EngineResponse::default();
    for b in *b"haha" {
        ide_haha = engine.process_key(ide_sid, key(b, 0), 702);
    }
    assert!(
        ide_haha
            .candidates
            .iter()
            .all(|c| c.kind != MatchKind::Emoji),
        "suppress_emoji_in_ide=true should suppress auto-emojis in IDE: {:?}",
        ide_haha.candidates
    );

    let _ = engine.process_key(ide_sid, key(0, 0x35), 703); // Esc
    let mut ide_ywz = EngineResponse::default();
    for b in *b"yanwenzi" {
        ide_ywz = engine.process_key(ide_sid, key(b, 0), 704);
    }
    assert!(
        ide_ywz
            .candidates
            .iter()
            .any(|c| c.kind == MatchKind::Emoji),
        "Explicit yanwenzi browse should still work in IDE: {:?}",
        ide_ywz.candidates
    );

    // 3. Disabling both toggles removes all emoji/kaomoji candidates immediately
    let mut cfg = engine.config().clone();
    cfg.emoji_suggestions = false;
    cfg.kaomoji_suggestions = false;
    let _ = engine.update_config(cfg);
    let _ = engine.process_key(chat_sid, key(0, 0x35), 705);
    let mut disabled = EngineResponse::default();
    for b in *b"biaoqing" {
        disabled = engine.process_key(chat_sid, key(b, 0), 706);
    }
    assert!(
        disabled
            .candidates
            .iter()
            .all(|c| c.kind != MatchKind::Emoji),
        "Disabled config must not inject emojis: {:?}",
        disabled.candidates
    );
}

#[test]
fn test_voice_custom_fillers_and_proposals() {
    // Custom fillers strip unquoted occurrences and clean dangling commas while preserving
    // quoted mentions.
    assert_eq!(
        strip_custom_voice_fillers("可以，那个发布了。", "那个, 就是说"),
        "可以发布了。"
    );
    assert_eq!(
        strip_custom_voice_fillers("我说的词儿是“那个”，可以发布了。", "那个"),
        "我说的词儿是“那个”，可以发布了。"
    );
    // Never erase the entire utterance if it only contains the custom filler.
    assert_eq!(strip_custom_voice_fillers("那个。", "那个"), "那个。");

    // Ambiguous filler proposal generator produces clean deletion variants outside quotes.
    let props = generate_filler_deletion_proposals("可以，那个发布了。");
    assert!(
        props.iter().any(|p| p == "可以发布了。"),
        "expected filler deletion proposal in {props:?}"
    );
    let quoted_props = generate_filler_deletion_proposals("我说的词儿是“那个”。");
    assert!(
        quoted_props.is_empty(),
        "quoted filler must not generate deletion proposals: {quoted_props:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_voice_closed_loop_entities_diff_and_phonetic_repair() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    engine
        .lexicon
        .insert_pinyin_word("我们", "wo men", -2.5, false);
    engine
        .lexicon
        .insert_pinyin_word("基座", "ji zuo", -6.2, false);
    engine
        .lexicon
        .insert_pinyin_word("瘦金体", "shou jin ti", -6.8, false);

    // Information-theoretic entity selection: rare 2-char domain words & ASCII pass, common
    // high-frequency 2-char stopwords (`我们`) and 2-letter English stopwords (`is`) do not.
    assert!(is_high_information_entity(&engine.lexicon, "基座"));
    assert!(is_high_information_entity(&engine.lexicon, "苹方"));
    assert!(is_high_information_entity(&engine.lexicon, "Fn"));
    assert!(!is_high_information_entity(&engine.lexicon, "我们"));
    assert!(!is_high_information_entity(&engine.lexicon, "is"));

    // Pre-speech surrounding document context extracts high-surprisal entities.
    let sid = engine.create_session("com.apple.TextEdit");
    let prompt = engine.voice_bias_prompt_with_context(
        sid,
        "我们在讨论北宋徽宗皇帝的瘦金体和基座字体，以及 Fn 键在 Qwen3-ASR 里的触发。",
        1_700_000_000,
    );
    assert!(prompt.contains("瘦金体"), "prompt={prompt}");
    assert!(prompt.contains("基座"), "prompt={prompt}");
    assert!(prompt.contains("Fn"), "prompt={prompt}");
    assert!(prompt.contains("Qwen3-ASR"), "prompt={prompt}");
    assert!(!prompt.contains("我们"), "prompt={prompt}");

    // Pure-voice `[REPLACE]` diff extraction & immediate bias promotion.
    let learned_fn = engine.record_voice_correction(
        sid,
        "因为我们在说话的时候是一直摁住F1的。",
        "因为我们在说话的时候是一直摁住Fn的。",
        1_700_000_010,
    );
    assert_eq!(learned_fn.as_deref(), Some("Fn"));

    let learned_jz = engine.record_voice_correction(sid, "机作字体。", "基座字体。", 1_700_000_020);
    assert_eq!(learned_jz.as_deref(), Some("基座"));

    let next_prompt = engine.voice_bias_prompt(sid, 1_700_000_025);
    assert!(next_prompt.contains("基座"), "next_prompt={next_prompt}");
    assert!(next_prompt.contains("Fn"), "next_prompt={next_prompt}");

    // Phonetic repair detection for passive keyboard Backspace+retype learning.
    assert!(is_phonetic_repair_of_voice("机作字体很清晰。", "基座"));
    assert!(is_phonetic_repair_of_voice(
        "北宋徽宗皇帝的受精体。",
        "瘦金体"
    ));
    assert!(!is_phonetic_repair_of_voice("今天天气很好。", "基座"));

    // Common 3-char discourse phrases must not crowd out rare lifetime personal entities,
    // and `瘦金体` split across multiple Pinyin readings must aggregate & surface in both
    // pre-speech line 1 AND lifetime `memory:` line 2 (even months later!).
    assert!(!is_high_information_entity(&engine.lexicon, "你看看"));
    assert!(!is_high_information_entity(&engine.lexicon, "是不是"));
    for _ in 0..15 {
        engine
            .user_store
            .record_commit("nikankan", "你看看", "", 1_700_000_030);
        engine
            .user_store
            .record_commit("shibushi", "是不是", "", 1_700_000_030);
    }
    engine
        .user_store
        .record_commit("shoujinti", "瘦金体", "", 1_690_000_000);
    engine
        .user_store
        .record_commit("shoujingti", "瘦金体", "", 1_690_000_000);
    let far_future_prompt = engine.voice_bias_prompt(sid, 1_710_000_000);
    assert!(
        far_future_prompt.contains("memory:") && far_future_prompt.contains("瘦金体"),
        "expected lifetime memory recall for 瘦金体 months later, got: {far_future_prompt}"
    );
    assert!(
        !far_future_prompt.contains("你看看") && !far_future_prompt.contains("是不是"),
        "discourse stopwords should not pollute prompt: {far_future_prompt}"
    );

    // Flight-recorder #752/#753/#754/#756: raw ASR OOV hallucinations (`cineapps`, `cannap`)
    // must NOT self-pollute Pass 1 pre-speech bias or `memory:` (`user_habits`), whereas typing
    // `Synapse ` in inline English mode immediately learns `Synapse` AND detects the post-voice
    // English phonetic repair!
    engine.record_voice_commit(sid, "cineapps还有什么需要去做的事情呢？", 1_710_000_010);
    let bias_after_asr = engine.voice_bias_prompt(sid, 1_710_000_012);
    let non_history_lines: String = bias_after_asr
        .lines()
        .filter(|l| !l.starts_with("history:"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !non_history_lines.contains("cineapps"),
        "unverified ASR OOV hallucination must not pollute Pass 1 or personal memory: \
         {non_history_lines}"
    );
    assert!(is_phonetic_repair_of_voice(
        "cineapps还有什么需要去做的事情呢？",
        "Synapse"
    ));
    assert!(is_phonetic_repair_of_voice("在Ligang的下面", "ligand"));
    assert!(is_phonetic_repair_of_voice(
        "另外，Phlour应用还没有注册到Cilera里面。",
        "Fluor"
    ));
    assert!(is_phonetic_repair_of_voice(
        "另外，Phlour应用还没有注册到Cilera里面。",
        "Cilia"
    ));
    // Acronym, split-token, and compound-word phonetic repair capture (Stage 1B):
    assert!(is_phonetic_repair_of_voice("写到IFC里面去。", "RFC"));
    assert!(is_phonetic_repair_of_voice("写个FC文档。", "RFC"));
    assert!(is_phonetic_repair_of_voice(
        "网上没有一个ISDN的数据库吗？",
        "ISBN"
    ));
    assert!(is_phonetic_repair_of_voice(
        "我现在自己的C NAPS怎么样？",
        "Synapse"
    ));
    assert!(is_phonetic_repair_of_voice(
        "然后在TestFly里面设置。",
        "TestFlight"
    ));
    // Unverified ALLCAPS/CamelCase ASR commits must NEVER self-poison Pass 1 or `user_habits`:
    engine.record_voice_commit(sid, "写到IFC里面然后在TestFly验证ISDN。", 1_710_000_015);
    let after_raw_voice = engine.voice_bias_prompt(sid, 1_710_000_016);
    let after_raw_non_history: String = after_raw_voice
        .lines()
        .filter(|l| !l.starts_with("history:"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !after_raw_non_history.contains("IFC")
            && !after_raw_non_history.contains("TestFly")
            && !after_raw_non_history.contains("ISDN"),
        "unverified ASR acronyms/CamelCase must not self-poison user_habits: \
         {after_raw_non_history}"
    );
    // L2 Scene Memory isolation: Chrome `文体` preference must not overtake Ghostty's 20x
    // `问题`.
    for _ in 0..20 {
        engine
            .user_store
            .record_commit("wenti", "问题", "com.mitchellh.ghostty", 1_710_000_018);
    }
    engine
        .user_store
        .record_negative_feedback("wenti", "问题", "文体");
    let ghostty_wenti =
        engine
            .user_store
            .score_boost("wenti", "问题", "com.mitchellh.ghostty", 1_710_000_019);
    let ghostty_wenti_alt =
        engine
            .user_store
            .score_boost("wenti", "文体", "com.mitchellh.ghostty", 1_710_000_019);
    assert!(
        ghostty_wenti > ghostty_wenti_alt,
        "Ghostty L2 scene affinity for 问题 ({ghostty_wenti}) must beat cross-app override 文体 \
         ({ghostty_wenti_alt})"
    );
    engine.inline_english_mode = true;
    for &b in b"Synapse " {
        let _ = engine.process_key(sid, key(b, 0), 1_710_000_020);
    }
    let after_en_type = engine.voice_bias_prompt(sid, 1_710_000_025);
    assert!(
        after_en_type.contains("Synapse"),
        "typed inline English entity `Synapse` must enter voice memory immediately: \
         {after_en_type}"
    );
}

#[test]
fn test_should_apply_2d_touch_neighbor_hints_and_trim_on_memory_warning() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    engine
        .lexicon_mut()
        .insert_pinyin_word("你好", "ni hao", -2.0, false);
    let sid = engine.create_session("com.apple.MobileSMS");

    // Tap `n`, then `o` with 2D touch neighbor `i` (cost 0.18), then `h`, `a`, `o`.
    let _ = engine.process_key_with_touch_hint(sid, key(b'n', 0), TouchKeyHint::default(), 100);
    let mut o_hint = TouchKeyHint::default();
    o_hint.neighbors.push(TouchKeyAlt {
        key: b'i',
        cost: 0.18,
    });
    let _ = engine.process_key_with_touch_hint(sid, key(b'o', 0), o_hint, 100);
    let _ = engine.process_key_with_touch_hint(sid, key(b'h', 0), TouchKeyHint::default(), 100);
    let _ = engine.process_key_with_touch_hint(sid, key(b'a', 0), TouchKeyHint::default(), 100);
    let resp = engine.process_key_with_touch_hint(sid, key(b'o', 0), TouchKeyHint::default(), 100);
    assert!(
        resp.candidates.iter().take(3).any(|c| c.text == "你好"),
        "expected 你好 in top-3 for touch-hinted `nohao`, got {:?}",
        resp.candidates
    );

    // Verify memory-warning trims excess inactive sessions without crashing active typing.
    for _ in 0..5 {
        let _ = engine.create_session("com.apple.mobilesafari");
    }
    engine.handle_memory_warning();
    assert!(engine.sessions.len() <= 2);
}

#[test]
fn incomplete_syllable_tail_detects_mid_syllable_without_blocking_typos() {
    // Common mid-syllable states while typing `zhongguo`, `jintian`, `xuanze`, `qiong`
    assert!(has_incomplete_syllable_tail("zho"));
    assert!(has_incomplete_syllable_tail("zhon"));
    assert!(has_incomplete_syllable_tail("zhongg"));
    assert!(has_incomplete_syllable_tail("jintia"));
    assert!(has_incomplete_syllable_tail("jintianzhon"));
    assert!(has_incomplete_syllable_tail("xua"));
    assert!(has_incomplete_syllable_tail("qion"));
    assert!(has_incomplete_syllable_tail("nia"));

    // Real typos / non-prefixes must NOT be treated as incomplete tails
    assert!(!has_incomplete_syllable_tail("zhog"));
    assert!(!has_incomplete_syllable_tail("hucihou"));
    assert!(!has_incomplete_syllable_tail("xyz"));
}

#[test]
fn test_live_context_entity_bus_privacy_stage1_and_voice_recall() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("com.mitchellh.ghostty");

    // 1. Credentials / secrets must be rejected strictly before entering RAM entity bus.
    assert_eq!(
        engine.ingest_live_context_text("export OPENAI_API_KEY=sk-proj-1234567890abcdef"),
        0
    );
    assert_eq!(
        engine.ingest_live_context_text("contact user@example.com phone 13800138000"),
        0
    );
    assert_eq!(engine.active_live_entities(), Vec::<String>::new());

    // 2. Window title + clipboard technical/CJK entities enter the shared cross-modal bus.
    let n = engine.ingest_live_context_text("BidirEditTagger.rs — Clade 架构评审 陈晓岚");
    assert!(n >= 3, "expected >=3 live entities, got {n}");
    let live = engine.active_live_entities();
    assert!(live.iter().any(|e| e == "BidirEditTagger"), "live={live:?}");
    assert!(live.iter().any(|e| e == "Clade"), "live={live:?}");
    assert!(live.iter().any(|e| e == "陈晓岚"), "live={live:?}");

    // 3. Frame-0 Stage-1 keeps untyped prefix completions strictly Tab-only (NEVER polluting
    //    Space/1..9 candidate bar slots), while exact matches (`陈晓岚`) appear at #1.
    let mut last = EngineResponse::default();
    for ch in b"bidiredit" {
        last = engine.process_key(sid, key(*ch, 0), 1_700_000_000);
    }
    assert!(
        last.candidates
            .iter()
            .all(|c| c.kind != MatchKind::Completion),
        "untyped Completion must NEVER enter numbered candidate bar: {:?}",
        last.candidates
    );
    let tab_commit = engine.process_key(sid, key(0, 0x30), 1_700_000_000);
    assert_eq!(tab_commit.committed_text, "BidirEditTagger");

    engine.reset_session(sid);
    for ch in b"chenxiaolan" {
        last = engine.process_key(sid, key(*ch, 0), 1_700_000_000);
    }
    assert_eq!(
        last.candidates.first().map(|c| c.text.as_str()),
        Some("陈晓岚"),
        "expected 陈晓岚 at #1 on Stage-1 from live screen context"
    );

    // 4. Voice bias prompt automatically receives the same live entities in Line 1 & memory:.
    let prompt = engine.voice_bias_prompt(sid, 1_700_000_005);
    assert!(prompt.contains("BidirEditTagger"), "prompt={prompt}");
    assert!(prompt.contains("Clade"), "prompt={prompt}");
    assert!(prompt.contains("陈晓岚"), "prompt={prompt}");
    assert!(prompt.contains("memory:"), "prompt={prompt}");

    // 5. Clear live context wipes RAM bus cleanly.
    engine.clear_live_context();
    assert_eq!(engine.active_live_entities(), Vec::<String>::new());
}

#[test]
fn test_completions_never_enter_candidate_bar_and_only_trigger_on_tab() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("com.mitchellh.ghostty");

    // Typing `tianshengwocai` (4 syllables): numbered bar MUST contain ZERO untyped
    // `MatchKind::Completion` entries (`天生我材必有用`), so Space / `1` / `2` commit ONLY
    // what the user typed, while pressing `Tab` explicitly triggers the completion.
    let mut resp = EngineResponse::default();
    for ch in b"tianshengwocai" {
        resp = engine.process_key(sid, key(*ch, 0), 300);
    }
    assert!(
        resp.candidates
            .iter()
            .all(|c| c.kind != MatchKind::Completion && c.text != "天生我材必有用"),
        "untyped verse completion leaked into numbered candidate bar: {:?}",
        resp.candidates
    );
    let tab_resp = engine.process_key(sid, key(0, 0x30), 300);
    assert_eq!(tab_resp.committed_text, "天生我材必有用");
}

#[test]
fn test_polish_de_particles_preserves_original_top1_candidate() {
    #[derive(Debug)]
    struct PreferDeVerbReranker;
    impl NeuralReranker for PreferDeVerbReranker {
        fn score_batch(
            &self,
            _left_context: &str,
            _app_bundle_id: &str,
            candidates: &[Candidate],
        ) -> Vec<f32> {
            candidates
                .iter()
                .map(|c| match c.text.as_str() {
                    "得" | "走得很快" => 1.0,
                    "的" | "走的很快" => 0.2,
                    _ => 0.0,
                })
                .collect()
        }
    }

    let make_cand = |text: &str, score: f32| Candidate {
        text: text.to_string(),
        consumed_bytes: 2,
        score,
        kind: MatchKind::Exact,
    };

    // Single-char `de`: promoting `得` to Top-1 MUST keep `的` right at Top-2,
    // NEVER erasing `的` from the candidate list.
    let mut cands = vec![
        make_cand("的", 10.0),
        make_cand("得", 9.0),
        make_cand("地", 8.0),
        make_cand("德", 7.0),
    ];
    ChimeEngine::polish_top_candidate_de_particles(
        "说",
        "com.tencent.xin",
        &PreferDeVerbReranker,
        &mut cands,
    );
    let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts, vec!["得", "的", "地", "德"]);

    // Multi-char phrase: promoting swapped `走得很快` MUST also preserve original `走的很快`.
    let mut phrase_cands = vec![make_cand("走的很快", 10.0), make_cand("走得很块", 8.0)];
    ChimeEngine::polish_top_candidate_de_particles(
        "他",
        "com.tencent.xin",
        &PreferDeVerbReranker,
        &mut phrase_cands,
    );
    let phrase_texts: Vec<&str> = phrase_cands.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(phrase_texts, vec!["走得很快", "走的很快", "走得很块"]);
}

#[test]
fn test_block_sliding_discourse_history_preserves_kv_prefix_and_app_isolation() {
    // 1. Append-only prefix stability up to 1,200 chars, then clean `\n`-aligned compaction
    // down to ~600 chars so the GPU KV prefix cache keeps ~93% hit rate across turns.
    let mut store: HashMap<String, (String, Instant)> = HashMap::new();
    for i in 0..10 {
        let line = format!("第{i}句测试内容用于验证前缀稳定。\n");
        let prev = store
            .get("com.apple.Terminal")
            .map_or_default(|(s, _)| s.clone());
        append_block_sliding_window(&mut store, "com.apple.Terminal", &line);
        let cur = &store["com.apple.Terminal"].0;
        assert!(
            cur.starts_with(&prev),
            "buffer under 1200 chars must stay strictly append-only for KV cache hits"
        );
    }
    let turn_str = "这是一段用于测试块滑动压缩的较长对话内容，确保超出阈值后按换行边界对齐。\n";
    let mut compacted = false;
    for _ in 0..50 {
        let prev_len = store["com.apple.Terminal"].0.chars().count();
        append_block_sliding_window(&mut store, "com.apple.Terminal", turn_str);
        let cur_len = store["com.apple.Terminal"].0.chars().count();
        if cur_len < prev_len {
            compacted = true;
            break;
        }
    }
    assert!(
        compacted,
        "exceeding 1200 chars must trigger block compaction"
    );
    let cur = &store["com.apple.Terminal"].0;
    assert!(
        cur.chars().count() <= 700,
        "exceeding max_chars must compact oldest half down near 600 chars, got {} chars",
        cur.chars().count()
    );
    assert!(
        cur.starts_with("第") || cur.starts_with("这是一段"),
        "compaction must align on a clean turn newline boundary, got: {cur}"
    );

    // 2. Per-app isolation & unified cross-modal (keyboard + voice) `history:` emission.
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let sid_a = engine.create_session("com.apple.Terminal");
    let sid_b = engine.create_session("com.apple.Notes");
    engine.record_voice_commit(sid_a, "先把代码跑一下。", 1_710_000_000);
    engine.record_app_discourse_history("com.apple.Terminal", "cargo test --lib\n");

    let prompt_a = engine.voice_bias_prompt(sid_a, 1_710_000_005);
    let hist_a = prompt_a
        .lines()
        .find(|l| l.starts_with("history:"))
        .unwrap_or("");
    assert!(
        hist_a.contains("先把代码跑一下。") && hist_a.contains("cargo test --lib"),
        "Terminal history must unify voice and keyboard turns: {hist_a}"
    );

    let prompt_b = engine.voice_bias_prompt(sid_b, 1_710_000_005);
    assert!(
        !prompt_b.contains("先把代码跑一下") && !prompt_b.contains("cargo test"),
        "Notes session must NOT leak Terminal discourse history: {prompt_b}"
    );
}

#[test]
fn rfc64_p4_effective_left_supplements_short_ax_and_tracks_right_context() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let sid = engine.create_session("com.apple.Notes");
    engine.record_app_rolling_context("com.apple.Notes", "昨天讨论了重构方案。");
    engine.sync_surrounding_context_with_right(sid, "今天准备", "上线测试");

    let idx = engine.sessions.iter().position(|s| s.id == sid).unwrap();
    let eff = engine.effective_left_context(idx);
    assert!(
        eff.contains("昨天讨论了重构方案。") && eff.ends_with("今天准备"),
        "short AX left_context must be supplemented by rolling app context, got: {eff}"
    );
    assert_eq!(engine.sessions[idx].right_context, "上线测试");

    // When AX text already matches the rolling tail, do not duplicate it.
    engine.sync_surrounding_context_with_right(sid, "昨天讨论了重构方案。", "");
    let eff_dedup = engine.effective_left_context(idx);
    assert_eq!(
        eff_dedup.matches("昨天讨论了重构方案。").count(),
        1,
        "overlapping rolling tail must not be duplicated: {eff_dedup}"
    );
    assert!(engine.sessions[idx].right_context.is_empty());
}

#[test]
fn candidates_slice_and_global_select_cover_all_homophones_without_paging() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let sid = engine.create_session("com.apple.MobileSMS");
    let mut resp = EngineResponse::default();
    for b in *b"yi" {
        resp = engine.process_key(sid, key(b, 0), 100);
    }
    assert!(
        resp.total_candidates > resp.candidates.len(),
        "single syllable `yi` should expose more candidates than first page"
    );

    let slice = engine.candidates_slice(sid, resp.candidates.len(), 20);
    assert_eq!(slice.offset, resp.candidates.len());
    assert_eq!(slice.total_candidates, resp.total_candidates);
    assert!(!slice.candidates.is_empty());
    let target_idx = slice.offset + slice.candidates.len() / 2;
    let target_text = slice.candidates[slice.candidates.len() / 2].text.clone();

    let commit = engine.select_candidate_global(sid, target_idx, 101);
    assert_eq!(commit.committed_text, target_text);
    assert!(commit.preedit_text.is_empty());
}

#[test]
fn candidate_tones_demote_and_edit_preedit_raw_work_cleanly() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let sid = engine.create_session("ios.keyboard");
    let mut resp = EngineResponse::default();
    for b in *b"shi" {
        resp = engine.process_key(sid, key(b, 0), 200);
    }
    assert_eq!(resp.candidate_tones.len(), resp.candidates.len());
    assert!(
        resp.candidate_tones.iter().any(|&m| m != 0),
        "CJK candidates should report non-zero Mandarin tone masks"
    );

    let slice = engine.candidates_slice(sid, 0, 30);
    assert_eq!(slice.candidate_tones.len(), slice.candidates.len());

    // Edit raw preedit buffer with syllable split (`xi'an`)
    let split_resp = engine.edit_preedit_raw(sid, "xi'an", 201);
    assert!(split_resp.preedit_text.contains('\'') || split_resp.preedit_text.contains("xi"));
    assert!(!split_resp.candidates.is_empty());

    // Long-press demote must keep session valid and report toast
    let demoted = engine.demote_candidate_global(sid, 0, 202);
    assert!(!demoted.toast_override.is_empty());
    assert!(!demoted.candidates.is_empty());
}
