//! Candle arms of the shared voice test suites (ownership: WS-V2; the `tagger` arm below is
//! WS-E's).
//!
//! The ASR device arms (gates V2.1 - V2.6) are the modules `fixtures`, `gates`, `invariants`,
//! `synthetic` and `timing` at the end of this file. With the fixtures of the port workspace they
//! judge the device against the dumps of the real engine on the CPU and on Metal; without them
//! the fixture tests print SKIP and pass (`CHIME_REQUIRE_FIXTURES=1` turns a skip into a failure)
//! and only the `synthetic` arm, which needs no fixture, runs:
//!
//! ```text
//! CHIME_REQUIRE_FIXTURES=1 CHIME_VOICE_GOLDEN_DIR=$CHIME_PORT/golden/voice \
//!   CHIME_MODELS=$CHIME_PORT/models CHIME_AUDIO_DIR=$CHIME_PORT/audio \
//!   CHIME_CPU_CLIPS=all CHIME_CPU_STREAMING=1 \
//!   cargo test -p chime-voice --no-default-features --features candle --lib candle::tests
//! ```
//!
//! `CHIME_CPU_CLIPS=all` and `CHIME_CPU_STREAMING=1` extend the CPU arms to every clip and to the
//! streaming replay (a subset otherwise: the CPU has no half-precision kernels and is slow), and
//! `CHIME_TEST_DEVICES=cpu|gpu` restricts the devices. The `#[ignore]`d tests are measurements and
//! a stress run, not gates: `timing` (under `with-bench-lock`, in release mode), the random-draft
//! stress and the verification-row measurement of `invariants`.

/// WS-E: the edit tagger arm (gate E.2). These tests are live (no `#[ignore]`); they need the
/// fixtures below and skip (print SKIP, pass) without them, so run them with
/// `CHIME_REQUIRE_FIXTURES=1` when the result matters:
///
/// ```text
/// CHIME_REQUIRE_FIXTURES=1 CHIME_GOLDEN_DIR=$CHIME_PORT/golden/neural CHIME_MODELS=$CHIME_PORT/models \
///   cargo test -p chime-voice --no-default-features --features candle --lib candle::tests::tagger
/// ```
///
/// * `CHIME_VOICE_GOLDEN_DIR` (default: `CHIME_GOLDEN_DIR/../voice`): `golden/voice`, the dumps of
///   the real Rust-MLX engine (`real_engine/tagger.{json,safetensors}`) and `tolerances.json`;
/// * `CHIME_EDIT_TAGGER_DIR` (default: `CHIME_MODELS/edit-tagger/edit_tagger`): the shipped pack.
///
/// What is judged (all thresholds come from the checked-in files, none from this code):
///
/// * tensors: `h_all`, `h_atoms`, `act`, `pnc`, `utt`, `ptr` of the 12 dumped drafts within
///   `tolerances.json` `edit_tagger.candle_tol`, on the CPU and on Metal, with an `F32`, an `F16`
///   and a `BF16` (the reference's own dtype) backbone;
/// * decisions: the per-atom argmaxes (near-tie rule below) and the whole `EditTagger` decision
///   (`APPEND:<text>` | `ABORT_NOOP` | `REWRITE_PREV`) of the 12 dumped drafts, and the 17
///   `ab_tagger` decisions of the pristine real engine, on the CPU and on the process-default
///   device.
///
/// Near-tie rule: a per-atom argmax may differ from the golden's only when the golden's own logits
/// are within `2 x candle_tol.max_abs` of each other at the two classes (the same shape as the
/// `2 x tol_lp` rule of the LM goldens). The whole-decision comparisons have no such escape.
///
/// The ignored tests are measurements: `tagger_latency_per_tag_call` (candle against MLX, under
/// `with-bench-lock`), `candle_and_mlx_taggers_decide_alike_on_synthetic_drafts` (A/B) and
/// `tf32_against_f32_on_the_real_pack` (the numerics of TF32 against `f32`, two child processes).
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::type_complexity
)]
mod tagger {
    use std::{
        collections::HashMap,
        fs,
        path::{Path, PathBuf},
        sync::{Mutex, PoisonError},
    };

    use chime_candle::{
        CandleBackend,
        device::{self, DType, Device},
    };
    use chime_nn::ComputeDevice;
    use safetensors::{Dtype, SafeTensors};
    use serde_json::Value;

    use super::super::tagger::CandleTaggerNet;
    use crate::{EditTagDecision, EditTagger, TaggerNet, edit_tagger::EditTaggerConfig};

    fn require_fixtures() -> bool {
        std::env::var_os("CHIME_REQUIRE_FIXTURES").is_some_and(|v| !v.is_empty() && v != "0")
    }

    fn skip<T>(what: &str) -> Option<T> {
        assert!(
            !require_fixtures(),
            "CHIME_REQUIRE_FIXTURES is set but {what} is unavailable"
        );
        eprintln!("SKIP: {what}");
        None
    }

    fn env_path(var: &str) -> Option<PathBuf> {
        std::env::var_os(var).map(PathBuf::from)
    }

    fn voice_golden_dir() -> Option<PathBuf> {
        let golden = env_path("CHIME_GOLDEN_DIR");
        [
            env_path("CHIME_VOICE_GOLDEN_DIR"),
            golden.clone(),
            golden.map(|g| g.join("..").join("voice")),
        ]
        .into_iter()
        .flatten()
        .find(|d| {
            d.join("real_engine/tagger.json").is_file() && d.join("tolerances.json").is_file()
        })
        .or_else(|| skip("CHIME_VOICE_GOLDEN_DIR (golden/voice) / CHIME_GOLDEN_DIR"))
    }

    fn pack_dir() -> Option<PathBuf> {
        [
            env_path("CHIME_EDIT_TAGGER_DIR"),
            env_path("CHIME_MODELS").map(|m| m.join("edit-tagger").join("edit_tagger")),
        ]
        .into_iter()
        .flatten()
        .find(|d| d.join("model.safetensors").is_file() && d.join("config.json").is_file())
        .or_else(|| skip("CHIME_EDIT_TAGGER_DIR / CHIME_MODELS (the edit-tagger pack)"))
    }

    fn read_json(path: &Path) -> Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    /// The `f32` tensors of a safetensors file by name.
    fn read_f32(path: &Path) -> HashMap<String, Vec<f32>> {
        let bytes = fs::read(path).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        st.tensors()
            .into_iter()
            .filter(|(_, view)| view.dtype() == Dtype::F32)
            .map(|(name, view)| {
                let data = view
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                (name, data)
            })
            .collect()
    }

    #[derive(Clone, Copy, Debug)]
    struct Tol {
        max_abs: f64,
        rms: f64,
    }

    fn tolerance(doc: &Value, kind: &str) -> Tol {
        let c = &doc["edit_tagger"]["candle_tol"][kind];
        Tol {
            max_abs: c["max_abs"].as_f64().unwrap(),
            rms: c["rms"].as_f64().unwrap(),
        }
    }

    /// `max|C-G| <= max_abs && rms(C-G) <= rms`; returns the measured `(max, rms)`.
    fn judge(what: &str, got: &[f32], want: &[f32], tol: Tol) -> Result<(f64, f64), String> {
        if got.len() != want.len() {
            return Err(format!(
                "{what}: length {} != golden {}",
                got.len(),
                want.len()
            ));
        }
        let (mut max, mut at, mut sq) = (0.0_f64, 0, 0.0_f64);
        for (i, (&c, &g)) in got.iter().zip(want).enumerate() {
            let d = f64::from(c) - f64::from(g);
            if d.is_nan() {
                return Err(format!("{what}: NaN at [{i}] (got {c}, golden {g})"));
            }
            if d.abs() > max {
                (max, at) = (d.abs(), i);
            }
            sq += d * d;
        }
        #[allow(clippy::cast_precision_loss)]
        let rms = (sq / got.len().max(1) as f64).sqrt();
        if max > tol.max_abs || rms > tol.rms {
            return Err(format!(
                "{what}: max|C-G| = {max:.3e} at [{at}] (tol {:.3e}), rms = {rms:.3e} (tol {:.3e})",
                tol.max_abs, tol.rms
            ));
        }
        Ok((max, rms))
    }

    /// The first index of the largest value (the reference engine's `argmax`).
    fn argmax(row: &[f32]) -> usize {
        let mut best = 0;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        best
    }

    /// The near-tie rule for one row of `classes` logits (see the module comment): the candle
    /// argmax `got` is accepted when it is the golden's, or when the golden's logits of the two
    /// classes differ by at most `2 x tol`.
    fn argmax_agrees(got: usize, golden_row: &[f32], tol: Tol) -> bool {
        let want = argmax(golden_row);
        got == want || f64::from(golden_row[want] - golden_row[got]) <= 2.0 * tol.max_abs
    }

    fn devices() -> Vec<Device> {
        let mut v = vec![Device::Cpu];
        if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
            return v;
        }
        if let Ok(gpu) = device::select(ComputeDevice::Gpu) {
            v.push(gpu);
        }
        v
    }

    fn ints<T: TryFrom<u64>>(v: &Value) -> Vec<T> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| T::try_from(x.as_u64().unwrap()).ok().unwrap())
            .collect()
    }

    fn strings(v: &Value) -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect()
    }

    fn tagger_config(pack: &Path) -> EditTaggerConfig {
        serde_json::from_slice(&fs::read(pack.join("config.json")).unwrap()).unwrap()
    }

    #[test]
    fn edit_tagger_tensors_match_the_real_engine_on_cpu_and_metal() {
        let Some(voice) = voice_golden_dir() else {
            return;
        };
        let Some(pack) = pack_dir() else {
            return;
        };
        let dump = read_json(&voice.join("real_engine/tagger.json"));
        let golden = read_f32(&voice.join("real_engine/tagger.safetensors"));
        let tolerances = read_json(&voice.join("tolerances.json"));
        let cfg = tagger_config(&pack);
        let cases = dump["cases"].as_object().unwrap();
        assert_eq!(cases.len(), 12, "the dump has 12 drafts");

        for device in devices() {
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let net = CandleTaggerNet::load_on(&pack, &cfg, &device, dtype).unwrap();
                let label = format!("{dtype:?} on {}", device::name(&device));
                let mut failures = Vec::new();
                let mut worst: HashMap<&str, f64> = HashMap::new();
                let mut near_ties = 0usize;
                let (mut judged, mut decisions) = (0usize, 0usize);
                for (name, case) in cases {
                    let pre = &case["pre"];
                    let ids: Vec<u32> = ints(&pre["ids"]);
                    let atom_pos: Vec<usize> = ints(&pre["atom_pos"]);
                    let ent_pos: Vec<usize> = ints(&pre["ent_pos"]);
                    let taps = net.taps(&ids, &atom_pos, &ent_pos).unwrap();
                    let mut check = |kind: &'static str, key: &str, got: &[f32]| {
                        let want = &golden[&format!("{name}.tag.{key}")];
                        let tol = tolerance(&tolerances, kind);
                        judged += 1;
                        match judge(&format!("{name}.{key} ({label})"), got, want, tol) {
                            Ok((max, _)) => {
                                let r = worst.entry(kind).or_insert(0.0);
                                *r = r.max(max / tol.max_abs);
                            }
                            Err(e) => failures.push(e),
                        }
                    };
                    check("h_all", "h_all", &taps.h_all);
                    check("h_all", "h_atoms", &taps.h_atoms);
                    check("act", "act", &taps.act);
                    check("pnc", "pnc", &taps.pnc);
                    check("utt", "utt", &taps.utt);
                    if let Some(ptr) = &taps.ptr {
                        check("ptr", "ptr", ptr);
                    }

                    // the argmax decisions the heads produce, under the near-tie rule
                    let heads = net.tag(&ids, &atom_pos, &ent_pos).unwrap();
                    let utt_cls = i32::try_from(pre["utt_cls"].as_i64().unwrap()).unwrap();
                    if heads.utt_pred != utt_cls {
                        failures.push(format!(
                            "{name}: utt class {} != {utt_cls} ({label})",
                            heads.utt_pred
                        ));
                    }
                    decisions += 1;
                    let g_act = &golden[&format!("{name}.tag.act")];
                    let g_pnc = &golden[&format!("{name}.tag.pnc")];
                    for (i, (pred, row)) in heads.act_pred.iter().zip(g_act.chunks(4)).enumerate() {
                        // without entities the action is argmaxed over KEEP/DEL only
                        let row = if ent_pos.is_empty() { &row[..2] } else { row };
                        let got = usize::try_from(*pred).unwrap();
                        if !argmax_agrees(got, row, tolerance(&tolerances, "act")) {
                            failures.push(format!(
                                "{name}: action of atom {i} is {pred}, golden {row:?} ({label})"
                            ));
                        } else if got != argmax(row) {
                            near_ties += 1;
                        }
                        decisions += 1;
                    }
                    for (i, (pred, row)) in heads.punct_pred.iter().zip(g_pnc.chunks(7)).enumerate()
                    {
                        let got = usize::try_from(*pred).unwrap();
                        // the aborted draft's punctuation is never used (utt decides) and its
                        // golden margin is 0.004
                        if utt_cls == 0 || utt_cls == 2 {
                            if !argmax_agrees(got, row, tolerance(&tolerances, "pnc")) {
                                failures.push(format!(
                                    "{name}: punct of atom {i} is {pred}, golden {row:?} ({label})"
                                ));
                            } else if got != argmax(row) {
                                near_ties += 1;
                            }
                            decisions += 1;
                        }
                    }
                    if let (Some(got), false) = (&heads.ptr_pred, ent_pos.is_empty()) {
                        let g_ptr = &golden[&format!("{name}.tag.ptr")];
                        let cols = ent_pos.len();
                        for (i, (pred, row)) in got.iter().zip(g_ptr.chunks(cols)).enumerate() {
                            let got = usize::try_from(*pred).unwrap();
                            if !argmax_agrees(got, row, tolerance(&tolerances, "ptr")) {
                                failures.push(format!(
                                    "{name}: pointer of atom {i} is {pred}, golden {row:?} \
                                     ({label})"
                                ));
                            } else if got != argmax(row) {
                                near_ties += 1;
                            }
                            decisions += 1;
                        }
                    }
                }
                let mut worst: Vec<_> = worst.into_iter().collect();
                worst.sort_by(|a, b| a.0.cmp(b.0));
                eprintln!(
                    "tagger tensors ({label}): {judged} judged, {decisions} argmax decisions \
                     ({near_ties} near-ties), worst max_abs / tolerance {worst:.3?}"
                );
                assert!(
                    failures.is_empty(),
                    "{} violations:\n{}",
                    failures.len(),
                    failures.join("\n")
                );
            }
        }
    }

    /// Serializes the tests that flip the process-wide CPU switch (and restores it).
    static DEVICE_SWITCH: Mutex<()> = Mutex::new(());

    struct ForcedCpu<'a>(#[allow(dead_code)] std::sync::MutexGuard<'a, ()>);

    impl Drop for ForcedCpu<'_> {
        fn drop(&mut self) {
            device::set_force_cpu(false);
        }
    }

    /// Runs `f` once per device policy: the CPU forced (what `chime_voice_inprocess_set_cpu_mode`
    /// does), then the default (Metal when there is a GPU).
    fn on_each_default_device(f: impl Fn(&str)) {
        let guard = DEVICE_SWITCH.lock().unwrap_or_else(PoisonError::into_inner);
        let _restore = ForcedCpu(guard);
        device::set_force_cpu(true);
        f("cpu");
        if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
            return;
        }
        device::set_force_cpu(false);
        f(if device::gpu_available() {
            "metal"
        } else {
            "cpu (no gpu)"
        });
    }

    fn render(d: &Result<EditTagDecision, crate::VoiceError>) -> String {
        match d {
            Ok(EditTagDecision::Append(t)) => format!("APPEND:{t}"),
            Ok(EditTagDecision::AbortNoop) => "ABORT_NOOP".to_string(),
            Ok(EditTagDecision::RewritePrev) => "REWRITE_PREV".to_string(),
            Err(e) => format!("ERROR:{e}"),
        }
    }

    #[test]
    fn edit_tagger_decisions_equal_the_real_engine_dump() {
        let Some(voice) = voice_golden_dir() else {
            return;
        };
        let Some(pack) = pack_dir() else {
            return;
        };
        let dump = read_json(&voice.join("real_engine/tagger.json"));
        let cases = dump["cases"].as_object().unwrap();
        on_each_default_device(|device| {
            let tagger = EditTagger::<CandleBackend>::load_from_dir(&pack).unwrap();
            let mut failures = Vec::new();
            for (name, case) in cases {
                let entities = strings(&case["entities"]);
                let prev = case["prev_text"].as_str();
                let has_prev = case["has_prev"].as_bool().unwrap();
                let draft = case["draft"].as_str().unwrap();
                let got = render(&tagger.edit_draft_with_prev(draft, &entities, prev, has_prev));
                let want = case["decision"].as_str().unwrap();
                if got != want {
                    failures.push(format!(
                        "[{name}] on {device}: got {got:?}, the real engine {want:?}"
                    ));
                }
            }
            eprintln!(
                "tagger decisions on {device}: {} drafts, {} differ",
                cases.len(),
                failures.len()
            );
            assert!(failures.is_empty(), "{}", failures.join("\n"));
        });
    }

    /// The 17 drafts of the `ab_tagger` scratch driver (the 16 flight-recorder cases of the repo's
    /// own end-to-end test and one without entities) with the decisions the PRISTINE real engine
    /// printed for them (`generic.proto/real-model-ab/voice-base-tagger.txt`, frozen before the
    /// seam existed; the MLX path of this tree reproduces it byte for byte).
    #[allow(clippy::type_complexity)]
    const AB_TAGGER: [(&str, &str, &[&str], bool, &str); 17] = [
        (
            "fr445_qa",
            "此次训练预计多久结束？然后在队列里还有哪些东西要做？",
            &["几多"],
            false,
            r#"Ok(Append("此次训练预计多久结束？然后在队列里还有哪些东西要做？"))"#,
        ),
        (
            "fr446_debug",
            "你再看一下debug，我不是这么说的。",
            &["debug"],
            false,
            r#"Ok(Append("你再看一下debug，我不是这么说的。"))"#,
        ),
        (
            "fr411_a100",
            "a一百如果要进行训练，那还用得着这个吗？",
            &["A100", "GPU"],
            false,
            r#"Ok(Append("A100如果要进行训练，那还用得着这个吗？"))"#,
        ),
        (
            "fr447_a100",
            "因为为什么这些图你不直接在A1一百上面出呢？",
            &["出了", "是要", "A100", "AI"],
            false,
            r#"Ok(Append("因为为什么这些图你不直接在A100上面出呢？"))"#,
        ),
        (
            "fr424_ml",
            "第二句我可能把ML说成L M。",
            &["ML", "Colab", "Collab"],
            false,
            r#"Ok(Append("第二句我可能把ML说成L M。"))"#,
        ),
        (
            "fr420_skill",
            "更新到 L M Training 的 skill 里面。",
            &["ML Training", "Skill", "Colab"],
            false,
            r#"Ok(Append("更新到ML Training的skill里面。"))"#,
        ),
        (
            "fr444_pm",
            "你以前有post mortem没有写到clade里面而只是写到你自己的那个目录下面的吗？\
             检查一下把该放上去的都放上去。",
            &["clade", "postmortem", "Cloud", "climate"],
            false,
            r#"Ok(Append("你以前有postmortem没有写到clade里面而只是写到你自己的那个目录下面的吗？检查一下把该放上去的都放上去。"))"#,
        ),
        (
            "fr176_short",
            "大样。",
            &["大样"],
            false,
            r#"Ok(Append("大样。"))"#,
        ),
        (
            "fr460_short_num",
            "五十。",
            &["A100", "GPU"],
            true,
            r#"Ok(Append("五十。"))"#,
        ),
        (
            "fr461_short_hi",
            "你好。",
            &["A100", "Colab"],
            true,
            r#"Ok(Append("你好。"))"#,
        ),
        (
            "fr465_short_lat",
            "耗时。",
            &["GPU", "MLX"],
            true,
            r#"Ok(Append("耗时。"))"#,
        ),
        (
            "fr471_halluc",
            "就出现了一次这种呃幻觉。",
            &["A100"],
            true,
            r#"Ok(Append("就出现了一次这种幻觉。"))"#,
        ),
        (
            "fr52_filler",
            "让GPU能够，呃，去干那些，有高价值的事情。",
            &["GPU"],
            false,
            r#"Ok(Append("让GPU能够去干那些，有高价值的事情。"))"#,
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
            r#"Ok(Append("在提升每一个特定字体的问题的时候，我觉得。这个代码需要写的非常小心，结构要非常的好，最好是它就是一个一个小的building block，然后在各个。字体的配置文件里面去引用对应的building block，对这样的话就，使得整个系统非常的。具有可扩展性，同时又不是，就是很多if else，甚至，在这个代码里面还需要去了解。当下正在做哪一个字体。"))"#,
        ),
        ("fr_abort", "呃，算了。", &["A100"], false, "Ok(AbortNoop)"),
        (
            "fr_rewrite",
            "不对，改成四点吧。",
            &["A100"],
            true,
            "Ok(RewritePrev)",
        ),
        (
            "no_entities",
            "今天天气很好，呃，我们去公园吧。",
            &[],
            false,
            r#"Ok(Append("今天天气很好，我们去公园吧。"))"#,
        ),
    ];

    #[test]
    fn edit_tagger_decisions_equal_the_17_ab_tagger_decisions() {
        let Some(pack) = pack_dir() else {
            return;
        };
        on_each_default_device(|device| {
            let tagger = EditTagger::<CandleBackend>::load_from_dir(&pack).unwrap();
            let mut failures = Vec::new();
            for (name, draft, entities, has_prev, want) in AB_TAGGER {
                let ents: Vec<String> = entities.iter().map(|s| (*s).to_string()).collect();
                let got = format!("{:?}", tagger.edit_draft(draft, &ents, has_prev));
                if got != want {
                    failures.push(format!(
                        "[{name}] on {device}:\n  got  {got}\n  want {want}"
                    ));
                }
            }
            eprintln!(
                "ab_tagger on {device}: {} cases, {} differ",
                AB_TAGGER.len(),
                failures.len()
            );
            assert!(failures.is_empty(), "{}", failures.join("\n"));
        });
    }

    /// The shortest synthetic text of the latency test, in tokens: it puts its atoms at the
    /// positions 1 to `len - 9` and two entities at `len - 6` and `len - 3`, so a text of fewer
    /// tokens has no atom and the call fails with `edit tagger: forward: no atoms`.
    const SHORTEST_TIMING_LEN: usize = 10;

    /// The longest synthetic text of the latency test, in tokens: the positions that the tables
    /// of the model cover (`MAX_POSITIONS` of `tagger.rs`, which is private to that module, so
    /// this is a copy of it: `the_positions_of_the_model_are_the_copy_of_the_timing_knob` in the
    /// tests of that module pins the number, so that the two are changed together). A longer text
    /// is refused in the forward pass, in the middle of the sweep.
    const LONGEST_TIMING_LEN: usize = 1024;

    /// The lengths of the synthetic inputs of the latency test: the three default ones, or the
    /// token counts that `CHIME_TIMING_LENS` lists (comma separated, each between
    /// [`SHORTEST_TIMING_LEN`] and [`LONGEST_TIMING_LEN`]). An error says what is wrong with the
    /// knob and what it accepts. The test reads it first thing: a length that cannot work would
    /// otherwise abort the sweep in the middle of it, after part of a recording of the pipelines
    /// was written (and a huge one would be allocated before anything fails).
    fn timing_lens(knob: Option<&str>) -> Result<Vec<usize>, String> {
        let Some(knob) = knob else {
            return Ok(vec![128, 256, 512]);
        };
        let mut lens = Vec::new();
        for word in knob.split(',') {
            let word = word.trim();
            let len: usize = word.parse().map_err(|_| {
                format!(
                    "CHIME_TIMING_LENS={knob:?}: {word:?} is not a number of tokens (comma \
                     separated token counts from {SHORTEST_TIMING_LEN} to {LONGEST_TIMING_LEN} \
                     are expected)"
                )
            })?;
            if len < SHORTEST_TIMING_LEN {
                return Err(format!(
                    "CHIME_TIMING_LENS={knob:?}: {len} is shorter than {SHORTEST_TIMING_LEN} \
                     tokens, so the synthetic text would have no atom (`edit tagger: forward: no \
                     atoms`): give token counts from {SHORTEST_TIMING_LEN} to {LONGEST_TIMING_LEN}"
                ));
            }
            if len > LONGEST_TIMING_LEN {
                return Err(format!(
                    "CHIME_TIMING_LENS={knob:?}: {len} is longer than the {LONGEST_TIMING_LEN} \
                     positions of the model, which would refuse the text in the middle of the \
                     sweep: give token counts from {SHORTEST_TIMING_LEN} to {LONGEST_TIMING_LEN}"
                ));
            }
            lens.push(len);
        }
        Ok(lens)
    }

    #[test]
    fn the_timing_lengths_are_three_by_default_and_a_list_when_asked_for() {
        assert_eq!(timing_lens(None), Ok(vec![128, 256, 512]));
        assert_eq!(timing_lens(Some("10")), Ok(vec![10]));
        assert_eq!(timing_lens(Some("10, 17,384")), Ok(vec![10, 17, 384]));
        assert_eq!(timing_lens(Some("1024")), Ok(vec![1024]));
    }

    #[test]
    fn a_timing_length_that_cannot_work_is_refused_with_a_message() {
        for knob in ["9", "10,9", "0", "3,128", "9,17"] {
            let why = timing_lens(Some(knob)).unwrap_err();
            assert!(why.contains("shorter than 10 tokens"), "{knob}: {why}");
            assert!(why.contains("CHIME_TIMING_LENS"), "{knob}: {why}");
        }
        for knob in ["1025", "10,2048", "999999999999"] {
            let why = timing_lens(Some(knob)).unwrap_err();
            assert!(why.contains("longer than the 1024"), "{knob}: {why}");
            assert!(why.contains("CHIME_TIMING_LENS"), "{knob}: {why}");
        }
        for knob in ["", "abc", "128,", ",128", "12.5", "-4", "128;256"] {
            let why = timing_lens(Some(knob)).unwrap_err();
            assert!(why.contains("is not a number of tokens"), "{knob:?}: {why}");
        }
    }

    /// The knob is judged before anything is done: the latency test, started with a length that
    /// cannot work, fails at once with the message, and has loaded nothing and started no recording
    /// (an `#[ignore]` test, so the child is started with `--ignored`; it needs no fixtures, the
    /// knob is read before they are looked for).
    #[test]
    fn a_bad_timing_length_stops_the_latency_test_before_anything_is_loaded_or_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let recording = dir.path().join("pipelines.txt");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "candle::tests::tagger::tagger_latency_per_tag_call",
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("CHIME_TIMING_LENS", "9,17")
            .env("CANDLE_METAL_RECORD_PIPELINES", &recording)
            .env("RUST_BACKTRACE", "0")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "a length of 9 tokens was accepted:\n{stderr}"
        );
        assert!(stderr.contains("shorter than 10 tokens"), "{stderr}");
        assert!(
            !stderr.contains("first call per input"),
            "the sweep had started when the knob was judged:\n{stderr}"
        );
        assert!(
            !recording.exists(),
            "a recording of the pipelines was started"
        );
    }

    /// Latency of one `tag` call (`TaggerNet::tag`: backbone, heads and the host readback) on the
    /// inputs of the 12 dumped drafts and two longer ones, candle against the MLX device in ONE
    /// process, calls interleaved round-robin so that slow drift of the machine hits every arm
    /// alike. Timing only: run it under `with-bench-lock`, never while compiling:
    ///
    /// ```text
    /// with-bench-lock env CHIME_TIMING_ITERS=200 cargo test --release -p chime-voice \
    ///   --features candle --lib candle::tests::tagger::tagger_latency -- --ignored --nocapture
    /// ```
    ///
    /// The MLX arm exists when the `mlx` feature is on (the default); `CHIME_TIMING_ARMS` selects
    /// the arms (`metal-f32,metal-f16,metal-bf16,cpu-f32,mlx`), `CHIME_TIMING_ITERS` the calls per
    /// input.
    #[test]
    #[ignore = "timing only: run under with-bench-lock (see the doc comment)"]
    fn tagger_latency_per_tag_call() {
        type Call<'a> = Box<dyn Fn(&[u32], &[usize], &[usize]) + 'a>;
        // the knob first: a bad one stops the test here, before a pack is loaded or a recording
        // (`CANDLE_METAL_RECORD_PIPELINES`) is started, not in the middle of the sweep
        let knob = match std::env::var("CHIME_TIMING_LENS") {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => panic!("CHIME_TIMING_LENS: {e}"),
        };
        let lens = timing_lens(knob.as_deref()).unwrap_or_else(|e| panic!("{e}"));
        let Some(voice) = voice_golden_dir() else {
            return;
        };
        let Some(pack) = pack_dir() else {
            return;
        };
        let iters: usize = std::env::var("CHIME_TIMING_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let dump = read_json(&voice.join("real_engine/tagger.json"));
        let cfg = tagger_config(&pack);

        // (name, ids, atom positions, entity positions)
        let mut inputs: Vec<(String, Vec<u32>, Vec<usize>, Vec<usize>)> = dump["cases"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, case)| {
                let pre = &case["pre"];
                (
                    name.clone(),
                    ints(&pre["ids"]),
                    ints(&pre["atom_pos"]),
                    ints(&pre["ent_pos"]),
                )
            })
            .collect();
        inputs.sort_by_key(|i| i.1.len());
        let longest = inputs.last().unwrap().clone();
        // (512 tokens is the longest text the large-M gate times: the attention is a quarter of
        // the call there, and a kernel that is slow for long queries shows). `CHIME_TIMING_LENS`
        // (comma separated token counts, at least 10, read at the top of the test) replaces the
        // three lengths: the recording of the warm-up manifests sweeps the row counts of the shape
        // classes of the kernels with it (`crates/candle/warmup/README.md`).
        for target in lens {
            let mut ids = Vec::new();
            while ids.len() < target {
                ids.extend(&longest.1);
            }
            ids.truncate(target);
            let atoms: Vec<usize> = (1..target - 8).collect();
            inputs.push((
                format!("synthetic{target}"),
                ids,
                atoms,
                vec![target - 6, target - 3],
            ));
        }

        // CHIME_TIMING_ARMS: comma separated subset of metal-f32, metal-f16, metal-bf16, cpu-f32,
        // mlx (default: the GPU arms and the reference engine; the CPU arm takes 50-800 ms per
        // call)
        let wanted = std::env::var("CHIME_TIMING_ARMS")
            .unwrap_or_else(|_| "metal-f32,metal-bf16,mlx".to_string());
        let wants = |arm: &str| wanted.split(',').any(|w| w.trim() == arm);
        let mut arms: Vec<(String, Call<'_>)> = Vec::new();
        let mut push_candle = |label: &str, device: &Device, dtype: DType| {
            let net = CandleTaggerNet::load_on(&pack, &cfg, device, dtype).unwrap();
            arms.push((
                label.to_string(),
                Box::new(move |ids, atoms, ents| {
                    net.tag(ids, atoms, ents).unwrap();
                }),
            ));
        };
        if let Some(gpu) = devices().into_iter().find(|d| !d.is_cpu()) {
            if wants("metal-f32") {
                push_candle("candle metal F32", &gpu, DType::F32);
            }
            if wants("metal-f16") {
                push_candle("candle metal F16", &gpu, DType::F16);
            }
            if wants("metal-bf16") {
                push_candle("candle metal BF16", &gpu, DType::BF16);
            }
        }
        if wants("cpu-f32") {
            push_candle("candle cpu F32", &Device::Cpu, DType::F32);
        }
        #[cfg(chime_mlx)]
        if wants("mlx") {
            let net = crate::edit_tagger_mlx::MlxTaggerNet::load(&pack, &cfg).unwrap();
            arms.push((
                "mlx (reference engine)".to_string(),
                Box::new(move |ids, atoms, ents| {
                    net.tag(ids, atoms, ents).unwrap();
                }),
            ));
        }
        assert!(
            !arms.is_empty(),
            "CHIME_TIMING_ARMS={wanted} selects no arm"
        );

        // the first call of every arm on every input, in order of growing size: kernel variants
        // and pipeline states a shape class needs are created on first use
        eprintln!("first call per input (milliseconds, each arm one call after loading)");
        for (name, ids, atoms, ents) in &inputs {
            eprint!("{name:<22}{:>5}", ids.len());
            for (arm, call) in &arms {
                let t0 = std::time::Instant::now();
                call(ids, atoms, ents);
                eprint!("  {arm}: {:>7.1}", t0.elapsed().as_secs_f64() * 1e3);
            }
            eprintln!();
        }
        // warm-up: every arm on every input (kernel compiles, allocator pools, caches)
        for (_, ids, atoms, ents) in &inputs {
            for (_, call) in &arms {
                for _ in 0..5 {
                    call(ids, atoms, ents);
                }
            }
        }
        let mut pooled: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
        eprintln!("{iters} interleaved calls per input and arm; microseconds p10 / p50 / p90");
        eprint!("{:<22}{:>5}", "input", "S");
        for (name, _) in &arms {
            eprint!("  {name:<24}");
        }
        eprintln!();
        for (name, ids, atoms, ents) in &inputs {
            let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(iters); arms.len()];
            for it in 0..iters {
                for k in 0..arms.len() {
                    let a = (it + k) % arms.len(); // rotate the order every iteration
                    let t0 = std::time::Instant::now();
                    arms[a].1(ids, atoms, ents);
                    times[a].push(t0.elapsed().as_secs_f64() * 1e6);
                }
            }
            eprint!("{name:<22}{:>5}", ids.len());
            for (a, t) in times.iter_mut().enumerate() {
                t.sort_by(f64::total_cmp);
                let q = |percent: usize| t[(t.len() - 1) * percent / 100];
                eprint!("  {:>6.0} /{:>6.0} /{:>6.0}   ", q(10), q(50), q(90));
                pooled[a].push(q(50));
            }
            eprintln!();
        }
        eprint!("{:<22}{:>5}", "median of the p50s", "");
        for p in &mut pooled {
            p.sort_by(f64::total_cmp);
            eprint!("  {:>24.0}", p[p.len() / 2]);
        }
        eprintln!();
    }

    /// A deterministic corpus of spoken-style drafts: the benchmark sentences with fillers
    /// (`呃，`, `嗯，`, `就是`, ...), repeated words, stray commas and a few entity lists drawn
    /// from a fixed pool plus the ASCII words of the sentence itself.
    fn synthetic_drafts(n: usize) -> Vec<(String, Vec<String>, bool)> {
        const FILLERS: [&str; 7] = ["呃，", "嗯，", "，呃，", "那个", "就是", "然后", "啊，"];
        const POOL: [&str; 9] = [
            "A100",
            "GPU",
            "Colab",
            "MLX",
            "debug",
            "Please",
            "postmortem",
            "ML",
            "clade",
        ];
        let tsv = fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/dev_suite.tsv"),
        )
        .unwrap();
        let sentences: Vec<&str> = tsv
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split('\t').nth(5))
            .filter(|s| s.chars().count() >= 4)
            .collect();
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |bound: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            usize::try_from(x % bound as u64).unwrap()
        };
        (0..n)
            .map(|_| {
                let base = sentences[next(sentences.len())];
                let mut chars: Vec<char> = base.chars().collect();
                if next(10) < 6 {
                    let at = next(chars.len() + 1);
                    let filler: Vec<char> = FILLERS[next(FILLERS.len())].chars().collect();
                    chars.splice(at..at, filler);
                }
                if next(4) == 0 && chars.len() >= 4 {
                    let at = next(chars.len() - 2);
                    let pair: Vec<char> = chars[at..at + 2].to_vec();
                    chars.splice(at..at, pair);
                }
                if next(5) == 0 {
                    let at = next(chars.len() + 1);
                    chars.insert(at, '，');
                }
                if next(2) == 0 && !chars.last().is_some_and(|c| "。？！".contains(*c)) {
                    chars.push('。');
                }
                let draft: String = chars.into_iter().collect();
                let mut entities: Vec<String> = Vec::new();
                for word in draft.split(|c: char| !c.is_ascii_alphanumeric()) {
                    if word.len() >= 2 && entities.len() < 3 {
                        entities.push(word.to_string());
                    }
                }
                for _ in 0..next(3) {
                    let e = POOL[next(POOL.len())].to_string();
                    if !entities.contains(&e) {
                        entities.push(e);
                    }
                }
                (draft, entities, next(7) == 0)
            })
            .collect()
    }

    /// The candle tagger decides like the MLX one on a corpus of synthetic spoken drafts: both
    /// engines in ONE process (the A/B build), whole `EditTagger` decisions compared. Informational
    /// (it asserts nothing: the gates are the dumps above): prints the rate and the drafts that
    /// differ, which can only be near-ties. Needs the `mlx` feature; `CHIME_DIFF_DRAFTS` sets the
    /// corpus size.
    #[cfg(chime_mlx)]
    #[test]
    #[ignore = "A/B differential: needs the MLX engine, takes about a minute (see the doc comment)"]
    fn candle_and_mlx_taggers_decide_alike_on_synthetic_drafts() {
        let Some(pack) = pack_dir() else {
            return;
        };
        let n: usize = std::env::var("CHIME_DIFF_DRAFTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(600);
        let candle = EditTagger::<CandleBackend>::load_from_dir(&pack).unwrap();
        let mlx = EditTagger::<chime_mlx::MlxBackend>::load_from_dir(&pack).unwrap();
        let mut differ = Vec::new();
        let (mut appended, mut aborted, mut rewritten) = (0usize, 0usize, 0usize);
        let drafts = synthetic_drafts(n);
        for (draft, entities, has_prev) in &drafts {
            let a = render(&candle.edit_draft(draft, entities, *has_prev));
            let b = render(&mlx.edit_draft(draft, entities, *has_prev));
            match a.split(':').next().unwrap() {
                "APPEND" => appended += 1,
                "ABORT_NOOP" => aborted += 1,
                _ => rewritten += 1,
            }
            if a != b {
                differ.push(format!(
                    "draft {draft:?} entities {entities:?} has_prev {has_prev}\n  candle {a}\n  \
                     mlx    {b}"
                ));
            }
        }
        eprintln!(
            "{} synthetic drafts: {appended} append, {aborted} abort, {rewritten} rewrite; {} \
             differ",
            drafts.len(),
            differ.len()
        );
        for d in &differ {
            eprintln!("{d}");
        }

        // Why they differ: the heads of both devices on the same input. The utterance logits
        // (candle) say how close `NORMAL` / `ABORT` / `REWRITE` were, the action logits how far
        // the two devices' logits are apart (candle runs F32, the reference BF16) and which atoms
        // sit within 0.35 of a DEL margin threshold (0.60 filler, 1.20 discourse pair, 2.20 other).
        let cfg = tagger_config(&pack);
        let bpe = chime_nn::ByteLevelBpe::from_dir(&pack).unwrap();
        let bos = bpe.raw_token_id("<|endoftext|>").unwrap();
        let device = device::default_device();
        let candle_net = CandleTaggerNet::load_on(&pack, &cfg, &device, DType::F32).unwrap();
        let mlx_net = crate::edit_tagger_mlx::MlxTaggerNet::load(&pack, &cfg).unwrap();
        for (draft, entities, _) in drafts.iter().filter(|(d, e, p)| {
            let a = render(&candle.edit_draft(d, e, *p));
            a != render(&mlx.edit_draft(d, e, *p))
        }) {
            let atoms = crate::split_edit_atoms(draft);
            let mut ids = vec![bos];
            let mut atom_pos = Vec::new();
            for a in &atoms {
                atom_pos.push(ids.len());
                let toks = bpe.encode_u32(a);
                if toks.is_empty() {
                    ids.push(bos);
                } else {
                    ids.extend(toks);
                }
            }
            let mut ent_pos = Vec::new();
            for (i, e) in entities.iter().enumerate() {
                ent_pos.push(ids.len());
                ids.extend(bpe.encode_u32(&format!("|{}:", i + 1)));
                ids.extend(bpe.encode_u32(e));
            }
            let (c, m) = (
                candle_net.tag(&ids, &atom_pos, &ent_pos).unwrap(),
                mlx_net.tag(&ids, &atom_pos, &ent_pos).unwrap(),
            );
            let taps = candle_net.taps(&ids, &atom_pos, &ent_pos).unwrap();
            let utt = &taps.utt;
            let mut sorted = utt.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let act_diff = c
                .act_logits
                .iter()
                .zip(&m.act_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let fragile: Vec<String> = c
                .act_logits
                .chunks(4)
                .enumerate()
                .filter_map(|(i, row)| {
                    let margin = row[1] - row[0];
                    [0.6f32, 1.2, 2.2]
                        .iter()
                        .any(|t| (margin - t).abs() < 0.35)
                        .then(|| format!("{}:{margin:.2}", atoms[i]))
                })
                .collect();
            eprintln!(
                "INPUT {{\"draft\": {draft:?}, \"ids\": {ids:?}, \"atom_pos\": {atom_pos:?}, \
                 \"ent_pos\": {ent_pos:?}}}"
            );
            for (i, atom) in atoms.iter().enumerate() {
                let (ca, ma) = (c.act_pred[i], m.act_pred[i]);
                let (cp, mp) = (c.punct_pred[i], m.punct_pred[i]);
                let (cq, mq) = (
                    c.ptr_pred.as_ref().map(|p| p[i]),
                    m.ptr_pred.as_ref().map(|p| p[i]),
                );
                if (ca, cp, cq) != (ma, mp, mq) {
                    eprintln!(
                        "  atom {i} {atom:?}: act candle {ca} mlx {ma} (candle logits {:.2?}), \
                         punct {cp}/{mp}, pointer {cq:?}/{mq:?}",
                        &c.act_logits[i * 4..i * 4 + 4]
                    );
                }
            }
            eprintln!(
                "{draft:?}\n  utt logits {utt:.2?} (margin {:.2}), classes candle {} mlx {}; \
                 punct classes differ at {} atoms; max |act logit candle - mlx| {act_diff:.2}; \
                 atoms near a DEL threshold {fragile:?}",
                sorted[0] - sorted[1],
                c.utt_pred,
                m.utt_pred,
                c.punct_pred
                    .iter()
                    .zip(&m.punct_pred)
                    .filter(|(a, b)| a != b)
                    .count(),
            );
        }
    }

    /// Set for the child of `tf32_against_f32_on_the_real_pack`: the directory it writes to.
    const TF32_DUMP: &str = "CHIME_TAGGER_TF32_DUMP";

    /// The child of the report: runs the tagger with an `F32` backbone on the default device over
    /// the 12 dumped drafts (the tensors of the heads and the argmax decisions of the heads) and
    /// the product decisions (`EditTagger`) of the 12 dumped drafts, the 17 `ab_tagger` cases and
    /// `CHIME_DIFF_DRAFTS` (default 600) synthetic drafts, and writes them to the directory. The
    /// environment of the process (`CANDLE_METAL_ALLOW_TF32`) says which precision it ran at.
    #[test]
    fn child_dumps_the_tensors_and_the_decisions() {
        let Some(dir) = chime_candle::hostile::child_value(TF32_DUMP) else {
            return;
        };
        let dir = PathBuf::from(dir);
        let (voice, pack) = (voice_golden_dir().unwrap(), pack_dir().unwrap());
        let dump = read_json(&voice.join("real_engine/tagger.json"));
        let cfg = tagger_config(&pack);
        let net =
            CandleTaggerNet::load_on(&pack, &cfg, &device::default_device(), DType::F32).unwrap();
        let write_f32 = |name: &str, v: &[f32]| {
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            fs::write(dir.join(name), bytes).unwrap();
        };
        for (name, case) in dump["cases"].as_object().unwrap() {
            let pre = &case["pre"];
            let ids: Vec<u32> = ints(&pre["ids"]);
            let atoms: Vec<usize> = ints(&pre["atom_pos"]);
            let ents: Vec<usize> = ints(&pre["ent_pos"]);
            let taps = net.taps(&ids, &atoms, &ents).unwrap();
            write_f32(&format!("{name}.h_all"), &taps.h_all);
            write_f32(&format!("{name}.act"), &taps.act);
            write_f32(&format!("{name}.pnc"), &taps.pnc);
            write_f32(&format!("{name}.utt"), &taps.utt);
            if let Some(ptr) = &taps.ptr {
                write_f32(&format!("{name}.ptr"), ptr);
            }
        }
        let tagger = EditTagger::<CandleBackend>::load_from_dir(&pack).unwrap();
        let mut lines = Vec::new();
        for (name, case) in dump["cases"].as_object().unwrap() {
            let entities = strings(&case["entities"]);
            let got = render(&tagger.edit_draft_with_prev(
                case["draft"].as_str().unwrap(),
                &entities,
                case["prev_text"].as_str(),
                case["has_prev"].as_bool().unwrap(),
            ));
            lines.push(format!("dump:{name}\t{got}"));
        }
        for (name, draft, entities, has_prev, _) in AB_TAGGER {
            let entities: Vec<String> = entities.iter().map(ToString::to_string).collect();
            lines.push(format!(
                "ab:{name}\t{}",
                render(&tagger.edit_draft(draft, &entities, has_prev))
            ));
        }
        let n: usize = std::env::var("CHIME_DIFF_DRAFTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(600);
        for (i, (draft, entities, has_prev)) in synthetic_drafts(n).iter().enumerate() {
            lines.push(format!(
                "synthetic:{i}\t{draft}\t{}",
                render(&tagger.edit_draft(draft, entities, *has_prev))
            ));
        }
        fs::write(dir.join("decisions.tsv"), lines.join("\n")).unwrap();
    }

    /// The numerics of TF32 against `f32` for the edit tagger on the real pack (the report of the
    /// decision to turn TF32 on for it): the tensors of the heads of the 12 dumped drafts and every
    /// decision (12 dumped drafts, 17 `ab_tagger` cases, `CHIME_DIFF_DRAFTS` synthetic drafts, 600
    /// by default) of two child processes, `CANDLE_METAL_ALLOW_TF32=0` and `=1`, are compared: the
    /// rms and the largest difference as a fraction of the rms and of the largest value of the
    /// `f32` tensor, the slope of the TF32 values on the `f32` ones (1 is no bias), the per-atom
    /// argmax flips of the heads with their margins, and the decisions that differ. Needs the
    /// fixtures and a GPU with the neural accelerators (without them the two runs are the same
    /// bits); the children run with the accelerators on whatever `CANDLE_METAL_DISABLE_NAX` and
    /// `CANDLE_METAL_NAX_FAIL_BUILD` say here (the other environment, `CANDLE_METAL_POISON`
    /// included, is inherited). Prints; it asserts only that the children ran and that the
    /// decisions of the 12 dumped drafts and of the 17 cases are the same:
    ///
    /// ```text
    /// CHIME_REQUIRE_FIXTURES=1 cargo test -p chime-voice --no-default-features --features candle \
    ///   --lib candle::tests::tagger::tf32_against_f32_on_the_real_pack -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "measurement: prints the numerics of TF32 against f32 on the real pack"]
    #[allow(clippy::many_single_char_names)]
    fn tf32_against_f32_on_the_real_pack() {
        let (Some(voice), Some(_)) = (voice_golden_dir(), pack_dir()) else {
            return;
        };
        let dump = read_json(&voice.join("real_engine/tagger.json"));
        let run = |tf32: &str| -> PathBuf {
            let dir = std::env::temp_dir()
                .join(format!("chime-tagger-tf32-{}-{tf32}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let run = chime_candle::hostile::run_test_env(
                "candle::tests::tagger::child_dumps_the_tensors_and_the_decisions",
                &[
                    (TF32_DUMP, Some(dir.to_str().unwrap())),
                    (chime_candle::tf32::ENV, Some(tf32)),
                    ("CANDLE_METAL_DISABLE_NAX", None),
                    ("CANDLE_METAL_NAX_FAIL_BUILD", None),
                ],
                chime_candle::hostile::Limits {
                    rss_mib: 4096,
                    time: std::time::Duration::from_secs(600),
                },
            );
            assert!(run.passed(), "{run}");
            dir
        };
        let (exact_dir, tf32_dir) = (run("0"), run("1"));
        let read = |dir: &Path, name: &str| -> Vec<f32> {
            let bytes = fs::read(dir.join(name)).unwrap();
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        eprintln!(
            "{:<20}{:>9}{:>14}{:>10}{:>10}{:>10}",
            "tensor (12 drafts)", "values", "rms diff/rms", "max/rms", "max/max", "slope"
        );
        let mut flips = Vec::new();
        for kind in ["h_all", "act", "pnc", "utt", "ptr"] {
            let (mut sq_diff, mut sq, mut max_diff, mut max, mut dot, mut n) =
                (0f64, 0f64, 0f64, 0f64, 0f64, 0usize);
            for name in dump["cases"].as_object().unwrap().keys() {
                if !exact_dir.join(format!("{name}.{kind}")).exists() {
                    continue;
                }
                let a = read(&exact_dir, &format!("{name}.{kind}"));
                let b = read(&tf32_dir, &format!("{name}.{kind}"));
                for (x, y) in a.iter().zip(&b) {
                    let (x, y) = (f64::from(*x), f64::from(*y));
                    sq_diff += (x - y).powi(2);
                    sq += x * x;
                    dot += x * y;
                    max_diff = max_diff.max((x - y).abs());
                    max = max.max(x.abs());
                    n += 1;
                }
                if kind == "act" || kind == "pnc" {
                    // the per-atom argmax of the two runs, with the margin of the f32 run
                    let width = if kind == "act" { 4 } else { 7 };
                    let top =
                        |r: &[f32]| (0..width).fold(0, |m, j| if r[j] > r[m] { j } else { m });
                    for (i, (ra, rb)) in a.chunks(width).zip(b.chunks(width)).enumerate() {
                        let (ta, tb) = (top(ra), top(rb));
                        if ta != tb {
                            flips.push(format!(
                                "{name} {kind} atom {i}: f32 picks {ta}, TF32 picks {tb}; the f32 \
                                 margin between them is {:.4}",
                                ra[ta] - ra[tb]
                            ));
                        }
                    }
                }
            }
            if n > 0 {
                let rms = (sq / n as f64).sqrt();
                eprintln!(
                    "{kind:<20}{n:>9}{:>14.2e}{:>10.2e}{:>10.2e}{:>10.5}",
                    (sq_diff / n as f64).sqrt() / rms,
                    max_diff / rms,
                    max_diff / max,
                    dot / sq
                );
            }
        }
        eprintln!(
            "{} per-atom argmax flips of the heads on the 12 dumped drafts",
            flips.len()
        );
        for f in &flips {
            eprintln!("  {f}");
        }
        let decisions = |dir: &Path| -> Vec<String> {
            fs::read_to_string(dir.join("decisions.tsv"))
                .unwrap()
                .lines()
                .map(str::to_string)
                .collect()
        };
        let (a, b) = (decisions(&exact_dir), decisions(&tf32_dir));
        assert_eq!(a.len(), b.len());
        let differ: Vec<(&String, &String)> = a.iter().zip(&b).filter(|(x, y)| x != y).collect();
        eprintln!(
            "decisions: {} drafts ({} dumped, {} ab_tagger, {} synthetic), {} differ between f32 \
             and TF32",
            a.len(),
            a.iter().filter(|l| l.starts_with("dump:")).count(),
            a.iter().filter(|l| l.starts_with("ab:")).count(),
            a.iter().filter(|l| l.starts_with("synthetic:")).count(),
            differ.len()
        );
        for (x, y) in &differ {
            eprintln!("  f32  {x}\n  TF32 {y}");
        }
        for dir in [&exact_dir, &tf32_dir] {
            let _ = fs::remove_dir_all(dir);
        }
        assert!(
            differ.iter().all(|(x, _)| x.starts_with("synthetic:")),
            "a decision of the 12 dumped drafts or of the 17 ab_tagger cases differs"
        );
    }
}

// ------------------------------------------------------------------------------------------------
// WS-V2: the ASR device arms (gates V2.1 - V2.6). The files live in `tests/`; the fixtures and the
// environment variables are documented in `tests/fixtures.rs`.
// ------------------------------------------------------------------------------------------------

mod fixtures;
mod gates;
mod hostile;
mod invariants;
mod memory;
mod pipeline;
mod synthetic;
mod tf32_policy;
mod timing;
mod wiring;
