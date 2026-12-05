//! C-ABI bridge for Chime's 100% offline MLX voice dictation (`chime_voice_*`).
//!
//! Audio PCM is pushed from `AVAudioEngine`'s realtime tap thread while Swift polls snapshots on
//! `@MainActor`; [`ChimeVoiceHandle`] is internally synchronized and thread-safe.

use std::{
    ffi::{CStr, c_char},
    path::PathBuf,
    sync::{Mutex, PoisonError},
    time::{Duration, Instant},
};

use chime_nn::{Backend, ComputeDevice};
use chime_voice::{
    DEFAULT_IDLE_EXIT_SECS, Qwen3AsrEngine, SAMPLE_RATE, StartSessionRequest, VoiceCoordinator,
    VoiceOutputStyle, has_speech_energy, run_stdio_worker,
};
use serde::Serialize;

use crate::{encode_json, ffi_guard, to_c_string};

/// Opaque thread-safe handle owned by Swift's `ChimeVoiceController`.
#[derive(Debug, Default)]
pub struct ChimeVoiceHandle {
    coordinator: VoiceCoordinator,
}

unsafe fn opt_str(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller passes null or a valid NUL-terminated UTF-8 string.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    if s.is_empty() { None } else { Some(s) }
}

unsafe fn with_voice_ref<T>(
    voice: *mut ChimeVoiceHandle,
    fallback: T,
    f: impl FnOnce(&VoiceCoordinator) -> T,
) -> T {
    if voice.is_null() {
        return fallback;
    }
    ffi_guard(fallback, || {
        // SAFETY: Caller guarantees `voice` is valid and internally synchronized.
        let handle = unsafe { &*voice };
        f(&handle.coordinator)
    })
}

/// Entry point invoked by `Chime.app/Contents/MacOS/Chime --voice-worker` BEFORE `IMKServer` or
/// `NSApplication` is ever initialized. Runs the isolated MLX ASR worker loop and returns an exit
/// status (`0` on clean exit, `1` on fatal error).
#[unsafe(no_mangle)]
pub extern "C" fn chime_voice_worker_main(idle_timeout_secs: u64) -> i32 {
    let secs = if idle_timeout_secs == 0 {
        DEFAULT_IDLE_EXIT_SECS
    } else {
        idle_timeout_secs
    };
    match std::panic::catch_unwind(|| run_stdio_worker(Duration::from_secs(secs))) {
        Ok(Ok(())) => 0,
        Ok(Err(_)) | Err(_) => 1,
    }
}

/// Allocates a voice coordinator handle (does not spawn a worker subprocess until dictation
/// starts).
#[unsafe(no_mangle)]
pub extern "C" fn chime_voice_new() -> *mut ChimeVoiceHandle {
    ffi_guard(std::ptr::null_mut(), || {
        Box::into_raw(Box::new(ChimeVoiceHandle::default()))
    })
}

/// Frees a [`ChimeVoiceHandle`] and terminates any warm worker subprocess.
///
/// # Safety
///
/// `voice` must be null or an un-freed pointer returned by [`chime_voice_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_free(voice: *mut ChimeVoiceHandle) {
    if !voice.is_null() {
        ffi_guard((), || {
            // SAFETY: Allocated via `Box::into_raw`.
            unsafe { drop(Box::from_raw(voice)) };
        });
    }
}

/// Starts a local MLX `Qwen3-ASR-0.6B` dictation session using `executable_path --voice-worker`.
/// Returns `NULL` on success, or an error string to free with [`crate::chime_string_free`].
///
/// # Safety
///
/// `voice` must be valid; path/prompt pointers must be null or valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_start(
    voice: *mut ChimeVoiceHandle,
    executable_path: *const c_char,
    model_dir: *const c_char,
    system_prompt: *const c_char,
    prev_commit: *const c_char,
    live_preview: bool,
    max_record_secs: u64,
    output_style: *const c_char,
) -> *mut c_char {
    if voice.is_null() {
        return to_c_string("voice handle is null");
    }
    // SAFETY: Caller contract.
    unsafe {
        with_voice_ref(voice, to_c_string("语音引擎内部异常"), |coord| {
            let (Some(exe), Some(dir)) = (opt_str(executable_path), opt_str(model_dir)) else {
                return to_c_string("缺少语音模型目录或可执行文件路径");
            };
            let prompt = opt_str(system_prompt).unwrap_or_default();
            let prev = opt_str(prev_commit).unwrap_or_default();
            let style = opt_str(output_style).map_or(VoiceOutputStyle::LightClean, |s| {
                VoiceOutputStyle::from_config_str(&s)
            });
            match coord.start_session(StartSessionRequest {
                executable_path: PathBuf::from(exe),
                model_dir: PathBuf::from(dir),
                system_prompt: prompt,
                prev_commit: prev,
                live_preview,
                max_record_secs,
                output_style: style,
            }) {
                Ok(()) => std::ptr::null_mut(),
                Err(e) => to_c_string(&e.to_string()),
            }
        })
    }
}

/// Appends `len` mono `16 kHz` `f32` PCM samples to the running session (non-blocking).
///
/// # Safety
///
/// `voice` must be null or valid; `samples` must point to `len` readable `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_push_pcm(
    voice: *mut ChimeVoiceHandle,
    samples: *const f32,
    len: usize,
) {
    if samples.is_null() || len == 0 {
        return;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_voice_ref(voice, (), |coord| {
            let pcm = std::slice::from_raw_parts(samples, len);
            coord.push_pcm(pcm);
        });
    }
}

/// Signals hotkey release; the worker completes final decoding and transitions to `done`.
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_stop(voice: *mut ChimeVoiceHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_voice_ref(voice, (), VoiceCoordinator::stop);
    }
}

/// Cancels the active dictation session and discards uncommitted text.
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_cancel(voice: *mut ChimeVoiceHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_voice_ref(voice, (), VoiceCoordinator::cancel);
    }
}

/// Marks the finished session idle after text has been committed (keeps worker warm for 120s).
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_end(voice: *mut ChimeVoiceHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_voice_ref(voice, (), VoiceCoordinator::end);
    }
}

/// Immediately shuts down the warm `--voice-worker` subprocess to reclaim 100% of unified memory.
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_shutdown_worker(voice: *mut ChimeVoiceHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_voice_ref(voice, (), VoiceCoordinator::shutdown_worker);
    }
}

/// Returns the current [`chime_voice::VoiceSnapshot`] encoded as JSON. Free with
/// [`crate::chime_string_free`].
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_snapshot(voice: *mut ChimeVoiceHandle) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_voice_ref(voice, std::ptr::null_mut(), |coord| {
            encode_json(&coord.take_snapshot())
        })
    }
}

// ---------------------------------------------------------------------------
// In-process voice engine FFI (for iOS `Chime.app`, where `fork/exec` is
// forbidden by sandbox Wall #2; `DES-359 §2 & §5.1`).
// ---------------------------------------------------------------------------

/// Thread-safe in-process MLX `Qwen3-ASR-0.6B` engine handle for iOS foreground dictation.
#[derive(Debug)]
pub struct ChimeInProcessVoiceHandle {
    engine: Mutex<Qwen3AsrEngine>,
    pcm_buffer: Mutex<Vec<f32>>,
}

#[derive(Debug, Serialize)]
struct InProcessVoiceResult {
    text: String,
    elapsed_ms: u64,
    audio_ms: u64,
    error: Option<String>,
}

/// Loads `Qwen3-ASR-0.6B` in-process from `model_dir` (no `fork/exec`). Returns null if loading
/// fails.
///
/// # Safety
///
/// `model_dir` must be a valid NUL-terminated UTF-8 path string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_inprocess_create(
    model_dir: *const c_char,
) -> *mut ChimeInProcessVoiceHandle {
    // SAFETY: Caller contract.
    let Some(dir) = (unsafe { opt_str(model_dir) }) else {
        return std::ptr::null_mut();
    };
    match Qwen3AsrEngine::load_from_dir(PathBuf::from(dir).as_path()) {
        Ok(engine) => {
            engine.warmup();
            Box::into_raw(Box::new(ChimeInProcessVoiceHandle {
                engine: Mutex::new(engine),
                pcm_buffer: Mutex::new(Vec::with_capacity(SAMPLE_RATE * 10)),
            }))
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// Appends `len` mono `16 kHz` `f32` PCM samples to the in-process voice buffer (capped at 120s).
///
/// # Safety
///
/// `handle` must be null or valid; `samples` must point to `len` readable `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_inprocess_push_pcm(
    handle: *mut ChimeInProcessVoiceHandle,
    samples: *const f32,
    len: usize,
) {
    if handle.is_null() || samples.is_null() || len == 0 {
        return;
    }
    // SAFETY: Caller guarantees `len` readable samples.
    let pcm = unsafe { std::slice::from_raw_parts(samples, len) };
    // SAFETY: `handle` is valid and internally synchronized.
    let h = unsafe { &*handle };
    let mut buf = h.pcm_buffer.lock().unwrap_or_else(PoisonError::into_inner);
    let max_samples = SAMPLE_RATE * 120;
    let room = max_samples.saturating_sub(buf.len());
    let take = room.min(pcm.len());
    buf.extend_from_slice(&pcm[..take]);
}

/// Discards buffered PCM audio without unloading the resident in-process MLX model.
///
/// # Safety
///
/// `handle` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_inprocess_reset(handle: *mut ChimeInProcessVoiceHandle) {
    if handle.is_null() {
        return;
    }
    // SAFETY: `handle` is valid and internally synchronized.
    let h = unsafe { &*handle };
    let mut buf = h.pcm_buffer.lock().unwrap_or_else(PoisonError::into_inner);
    buf.clear();
}

/// Flushes accumulated PCM audio through in-process `Qwen3-ASR-0.6B`, returning JSON
/// `{"text": "...", "elapsed_ms": N, "audio_ms": N, "error": null}`. Free with
/// [`crate::chime_string_free`].
///
/// # Safety
///
/// `handle` must be valid; `system_prompt` and `output_style` may be null or valid NUL-terminated
/// UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_inprocess_flush(
    handle: *mut ChimeInProcessVoiceHandle,
    system_prompt: *const c_char,
    output_style: *const c_char,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string(
            &serde_json::to_string(&InProcessVoiceResult {
                text: String::new(),
                elapsed_ms: 0,
                audio_ms: 0,
                error: Some("voice handle is null".into()),
            })
            .unwrap_or_else(|_| "{}".into()),
        );
    }
    // SAFETY: Caller contract.
    let prompt = unsafe { opt_str(system_prompt) }.unwrap_or_default();
    // SAFETY: Caller contract.
    let style = unsafe { opt_str(output_style) }.map_or(VoiceOutputStyle::LightClean, |s| {
        VoiceOutputStyle::from_config_str(&s)
    });
    // SAFETY: `handle` is valid and internally synchronized.
    let h = unsafe { &*handle };
    let mut pcm = {
        let mut buf = h.pcm_buffer.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::take(&mut *buf)
    };
    let audio_ms = (pcm.len() as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
    if pcm.is_empty() || !has_speech_energy(&pcm) {
        let res = InProcessVoiceResult {
            text: String::new(),
            elapsed_ms: 0,
            audio_ms,
            error: None,
        };
        return to_c_string(&serde_json::to_string(&res).unwrap_or_else(|_| "{}".into()));
    }
    // Pad 200 ms trailing silence for clean punctuation closure.
    pcm.resize(pcm.len() + SAMPLE_RATE / 5, 0.0);
    let t0 = Instant::now();
    let eng = h.engine.lock().unwrap_or_else(PoisonError::into_inner);
    let res = match eng.transcribe(&pcm, &prompt, 384) {
        Ok(raw) => InProcessVoiceResult {
            text: chime_voice::deliver_single_utterance(&eng, &raw, &prompt, style),
            elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            audio_ms,
            error: None,
        },
        Err(e) => InProcessVoiceResult {
            text: String::new(),
            elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            audio_ms,
            error: Some(e.to_string()),
        },
    };
    to_c_string(&serde_json::to_string(&res).unwrap_or_else(|_| "{}".into()))
}

/// Switches the MLX default compute device between Apple Accelerate CPU (`use_cpu = true`,
/// legally permitted while an iOS app runs in background audio mode!) and Metal GPU
/// (`use_cpu = false`, optimal for foreground dictation).
///
/// With the candle engine (`voice-candle`, no MLX) the switch sets the device policy of the candle
/// kit instead: `true` forces the CPU for every engine loaded afterwards, `false` releases it and
/// returns `false` when the machine has no GPU (an explicit GPU request is never downgraded
/// silently). A candle engine that is already loaded keeps the device it was loaded on.
///
/// # Safety
///
/// Must not race with an in-flight `chime_voice_inprocess_flush` call on another thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_inprocess_set_cpu_mode(use_cpu: bool) -> bool {
    let dev = if use_cpu {
        ComputeDevice::Cpu
    } else {
        ComputeDevice::Gpu
    };
    // SAFETY (contract): the Swift actor serializes device changes (see `# Safety` above); the
    // backend's `set_compute_device` documents the same requirement.
    <chime_voice::DefaultBackend as Backend>::set_compute_device(dev).is_ok()
}

/// Destroys an in-process voice handle and immediately reclaims resident MLX unified memory.
///
/// # Safety
///
/// `handle` must be null or an un-freed pointer returned by [`chime_voice_inprocess_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_inprocess_destroy(handle: *mut ChimeInProcessVoiceHandle) {
    if !handle.is_null() {
        // SAFETY: Allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(handle)) };
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod cpu_bg_tests {
    use super::*;

    #[test]
    #[ignore = "requires local installed voice model and debug WAV"]
    fn bench_cpu_vs_gpu_qwen3_asr_06b() {
        let model_dir = format!(
            "{}/Library/Application Support/Chime/voice-models/qwen3-asr-0.6b-a4e8d4-g64",
            std::env::var("HOME").unwrap_or_default()
        );
        let wav_path = format!(
            "{}/Library/Application Support/Chime/voice-debug/utt_1796101972132.wav",
            std::env::var("HOME").unwrap_or_default()
        );
        let raw = std::fs::read(&wav_path).expect("wav");
        let (chunks, _) = raw[44..].as_chunks::<2>();
        let pcm: Vec<f32> = chunks
            .iter()
            .map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0)
            .collect();

        let eng = Qwen3AsrEngine::load_from_dir(std::path::Path::new(&model_dir)).expect("load");
        eng.warmup();

        // 1. GPU
        <chime_voice::DefaultBackend as Backend>::set_compute_device(ComputeDevice::Gpu)
            .expect("gpu");
        let t0 = Instant::now();
        let gpu_txt = eng.transcribe(&pcm, "", 128).expect("gpu transcribe");
        let gpu_ms = t0.elapsed().as_millis();

        // 2. CPU (Accelerate AMX — background safe on iOS!)
        <chime_voice::DefaultBackend as Backend>::set_compute_device(ComputeDevice::Cpu)
            .expect("cpu");
        let t1 = Instant::now();
        let cpu_txt = eng.transcribe(&pcm, "", 128).expect("cpu transcribe");
        let cpu_ms = t1.elapsed().as_millis();

        // 3. CPU warm second run
        let t2 = Instant::now();
        let cpu_txt2 = eng.transcribe(&pcm, "", 128).expect("cpu transcribe 2");
        let cpu_ms2 = t2.elapsed().as_millis();

        eprintln!("GPU ({gpu_ms} ms): {gpu_txt}");
        eprintln!("CPU cold ({cpu_ms} ms): {cpu_txt}");
        eprintln!("CPU warm ({cpu_ms2} ms): {cpu_txt2}");
        assert_ne!(cpu_txt2, "");
    }
}
