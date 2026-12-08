//! Narrow C-ABI hourglass waist bridging `chime-core` to Swift 6 (`@MainActor` `AppKit`/IMK
//! on `macOS` and pure `UIKit` keyboard extension on `iOS`).

#[cfg(feature = "voice-mlx")]
mod voice;

use std::{
    ffi::{CStr, CString, c_char, c_void},
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use chime_core::{
    Candidate, ChimeConfig, ChimeEngine, EngineResponse, KeyEvent, NeuralReranker, TouchKeyAlt,
    TouchKeyHint,
};
use serde::Deserialize;
#[cfg(feature = "voice-mlx")]
pub use voice::*;

/// Opaque handle owned by Swift's `@MainActor final class ChimeEngineBridge`.
#[derive(Debug)]
pub struct ChimeEngineHandle {
    inner: ChimeEngine,
}

fn current_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Panic boundary ensuring no Rust panic can ever unwind across an `extern "C"` ABI boundary and
/// abort the host `macOS` `IMKServer` process.
pub(crate) fn ffi_guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

pub(crate) fn to_c_string(s: &str) -> *mut c_char {
    if !s.as_bytes().contains(&0) {
        return CString::new(s).map_or(std::ptr::null_mut(), CString::into_raw);
    }
    CString::new(s.replace('\0', "")).map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Serializes `val` directly into a NUL-terminated JSON `Vec<u8>` buffer (single allocation).
pub(crate) fn encode_json<T: serde::Serialize>(val: &T) -> *mut c_char {
    let mut buf = Vec::with_capacity(256);
    if serde_json::to_writer(&mut buf, val).is_err() {
        buf.clear();
        buf.extend_from_slice(b"{}");
    }
    if buf.contains(&0) {
        buf.retain(|&b| b != 0);
    }
    buf.push(0);
    CString::from_vec_with_nul(buf).map_or(std::ptr::null_mut(), CString::into_raw)
}

unsafe fn with_engine_mut<T>(
    engine: *mut ChimeEngineHandle,
    fallback: T,
    f: impl FnOnce(&mut ChimeEngine) -> T,
) -> T {
    if engine.is_null() {
        return fallback;
    }
    ffi_guard(fallback, || {
        // SAFETY: Caller guarantees `engine` is valid and isolated to `@MainActor`.
        let eng = unsafe { &mut *engine };
        f(&mut eng.inner)
    })
}

unsafe fn with_engine_ref<T>(
    engine: *mut ChimeEngineHandle,
    fallback: T,
    f: impl FnOnce(&ChimeEngine) -> T,
) -> T {
    if engine.is_null() {
        return fallback;
    }
    ffi_guard(fallback, || {
        // SAFETY: Caller guarantees `engine` is valid and non-null.
        let eng = unsafe { &*engine };
        f(&eng.inner)
    })
}

unsafe fn opt_cstr_to_path(ptr: *const c_char) -> Option<PathBuf> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller passes either null or a valid NUL-terminated UTF-8 string.
    let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s.into_owned()))
    }
}

/// Allocates an in-memory [`ChimeEngineHandle`] configured with default settings.
#[unsafe(no_mangle)]
pub extern "C" fn chime_engine_new() -> *mut ChimeEngineHandle {
    ffi_guard(std::ptr::null_mut(), || {
        Box::into_raw(Box::new(ChimeEngineHandle {
            inner: ChimeEngine::new(ChimeConfig::default()),
        }))
    })
}

/// Allocates a persistent [`ChimeEngineHandle`] backed by `app_support_dir` (`config.toml`,
/// `user_store.db`, `dicts/`, `neural/`) and optional `bundle_resources_dir/core.imedict`.
///
/// # Safety
///
/// Both pointers must be either null or valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_new_with_dirs(
    app_support_dir: *const c_char,
    bundle_resources_dir: *const c_char,
) -> *mut ChimeEngineHandle {
    ffi_guard(std::ptr::null_mut(), || {
        // SAFETY: Validated by `opt_cstr_to_path` precondition.
        let support = unsafe { opt_cstr_to_path(app_support_dir) };
        // SAFETY: Validated by `opt_cstr_to_path` precondition.
        let res = unsafe { opt_cstr_to_path(bundle_resources_dir) };

        let inner = if let Some(dir) = support {
            ChimeEngine::with_data_dir(&dir, res.as_deref()).unwrap_or_default()
        } else {
            ChimeEngine::default()
        };
        Box::into_raw(Box::new(ChimeEngineHandle { inner }))
    })
}

/// Frees a [`ChimeEngineHandle`] previously created by [`chime_engine_new`] or
/// [`chime_engine_new_with_dirs`].
///
/// # Safety
///
/// `engine` must be null or a valid un-freed pointer returned by `chime_engine_new*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_free(engine: *mut ChimeEngineHandle) {
    if !engine.is_null() {
        ffi_guard((), || {
            // SAFETY: Allocated via `Box::into_raw`.
            unsafe {
                drop(Box::from_raw(engine));
            }
        });
    }
}

/// Creates a lightweight session for `app_bundle_id` and returns its `session_id`.
///
/// # Safety
///
/// `engine` must be valid; `app_bundle_id` may be null or a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_session_create(
    engine: *mut ChimeEngineHandle,
    app_bundle_id: *const c_char,
) -> u64 {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, 0, |eng| {
            let bundle = if app_bundle_id.is_null() {
                String::new()
            } else {
                // SAFETY: Valid NUL-terminated string when non-null.
                CStr::from_ptr(app_bundle_id).to_string_lossy().into_owned()
            };
            eng.create_session(bundle)
        })
    }
}

/// Destroys `session_id` when an `IMKInputController` deactivates.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_session_destroy(engine: *mut ChimeEngineHandle, session_id: u64) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| eng.destroy_session(session_id));
    }
}

/// Resets active preedit state in `session_id`.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_reset_session(engine: *mut ChimeEngineHandle, session_id: u64) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| eng.reset_session(session_id));
    }
}

/// Clears active preedit on `IMKInputController.commitComposition` without wiping post-commit
/// `ghost_suggestion` (`⇥ 联想`)!
///
/// # Safety
///
/// `engine` must be valid. Non-null return must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_commit_composition(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.commit_composition_if_active(session_id))
        })
    }
}

/// Synchronizes `session_id`'s sliding `left_context` window from the host app's live text before
/// cursor when idle.
///
/// # Safety
///
/// `engine` must be valid; `surrounding_left` may be null or a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_sync_context(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    surrounding_left: *const c_char,
) {
    if surrounding_left.is_null() {
        return;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let text = CStr::from_ptr(surrounding_left).to_string_lossy();
            eng.sync_surrounding_context(session_id, &text);
        });
    }
}

/// Synchronizes both left and right surrounding document text around the cursor (`clade:RFC-64`
/// M2.6).
///
/// # Safety
///
/// `engine` must be valid; `surrounding_left` and `surrounding_right` may be null or valid
/// NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_sync_context_ex(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    surrounding_left: *const c_char,
    surrounding_right: *const c_char,
) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let left = if surrounding_left.is_null() {
                std::borrow::Cow::Borrowed("")
            } else {
                CStr::from_ptr(surrounding_left).to_string_lossy()
            };
            let right = if surrounding_right.is_null() {
                std::borrow::Cow::Borrowed("")
            } else {
                CStr::from_ptr(surrounding_right).to_string_lossy()
            };
            eng.sync_surrounding_context_with_right(session_id, &left, &right);
        });
    }
}

/// C callback signature fired by the background Metal GPU worker immediately upon emitting an
/// asynchronous Route-A, rerank, or ghost result (`clade:RFC-64` M4.2).
///
/// The callback MUST be non-blocking and thread-safe (e.g., `DispatchQueue.main.async`).
pub type ChimeAsyncWakeCallbackFn = unsafe extern "C" fn(ctx: *mut c_void);

#[cfg(feature = "neural-mlx")]
struct SendWakeCtx(*mut c_void);
#[cfg(feature = "neural-mlx")]
impl SendWakeCtx {
    const fn as_ptr(&self) -> *mut c_void {
        self.0
    }
}
// SAFETY: Caller guarantees `ctx` remains valid and thread-safe until unregistered (pass `NULL`
// callback) or engine destruction.
#[cfg(feature = "neural-mlx")]
unsafe impl Send for SendWakeCtx {}
#[cfg(feature = "neural-mlx")]
unsafe impl Sync for SendWakeCtx {}

/// Registers (or clears when `cb` is `NULL`) a push-notification callback invoked from the GPU
/// worker thread whenever an async result is ready to poll (`clade:RFC-64` M4.2).
///
/// # Safety
///
/// `engine` must be valid. When `cb` is `Some`, `ctx` must remain valid and safe to pass across
/// threads until unregistered via `cb = None` or `chime_engine_free(engine)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_register_async_wake_callback(
    engine: *mut ChimeEngineHandle,
    ctx: *mut c_void,
    cb: Option<ChimeAsyncWakeCallbackFn>,
) {
    #[cfg(feature = "neural-mlx")]
    {
        let wrapped = cb.map(|cb_fn| {
            let wake_ctx = SendWakeCtx(ctx);
            let cb_arc: chime_core::AsyncWakeCallback = std::sync::Arc::new(move || {
                // SAFETY: Caller guarantees `cb_fn` and `wake_ctx` are thread-safe and valid.
                unsafe {
                    cb_fn(wake_ctx.as_ptr());
                }
            });
            cb_arc
        });
        // SAFETY: Caller contract.
        unsafe {
            with_engine_mut(engine, (), |eng| {
                eng.set_async_wake_callback(wrapped);
            });
        }
    }
    #[cfg(not(feature = "neural-mlx"))]
    let _ = (engine, ctx, cb);
}

/// Toggles inline English mode on a clean `< 250ms` single Left-Shift tap, returning JSON.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_toggle_english(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp: EngineResponse = eng.toggle_inline_english(session_id);
            encode_json(&resp)
        })
    }
}

/// Toggles Chinese full-width (`。，`) vs ASCII (`.,`) punctuation, persisting to `config.toml`.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_toggle_punctuation(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp: EngineResponse = eng.toggle_punctuation(session_id);
            encode_json(&resp)
        })
    }
}

/// Toggles Chinese-English/number Pangu auto-spacing, persisting to `config.toml`.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_toggle_pangu_spacing(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp: EngineResponse = eng.toggle_pangu_spacing(session_id);
            encode_json(&resp)
        })
    }
}

/// Toggles the Doubao-style `5x5` expanded candidate grid (`grid_expanded`).
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_toggle_grid(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp: EngineResponse = eng.toggle_grid_expanded(session_id);
            encode_json(&resp)
        })
    }
}

/// Processes a single key event synchronously and returns a newly allocated JSON snapshot string.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_process_key(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    ascii_char: u8,
    key_code: u16,
    shift: bool,
    has_command_or_ctrl: bool,
    secure_input: bool,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp = eng.process_key(
                session_id,
                KeyEvent {
                    ascii_char,
                    key_code,
                    shift,
                    has_command_or_ctrl,
                    secure_input,
                },
                current_epoch_secs(),
            );
            encode_json(&resp)
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum JsonTouchKey {
    Char(String),
    Byte(u8),
}

#[derive(Debug, Deserialize)]
struct JsonTouchNeighbor {
    key: JsonTouchKey,
    cost: f32,
}

fn parse_touch_neighbors_json(raw: &str) -> TouchKeyHint {
    let mut hint = TouchKeyHint::default();
    let Ok(items) = serde_json::from_str::<Vec<JsonTouchNeighbor>>(raw) else {
        return hint;
    };
    for item in items {
        if hint.neighbors.len() >= 3 || !item.cost.is_finite() || item.cost < 0.0 {
            continue;
        }
        let key_byte = match item.key {
            JsonTouchKey::Byte(b) => b.to_ascii_lowercase(),
            JsonTouchKey::Char(s) => {
                let bytes = s.as_bytes();
                if bytes.len() == 1 {
                    bytes[0].to_ascii_lowercase()
                } else {
                    continue;
                }
            }
        };
        if key_byte.is_ascii_lowercase() {
            hint.neighbors.push(TouchKeyAlt {
                key: key_byte,
                cost: item.cost,
            });
        }
    }
    hint
}

/// Processes a single key event with optional 2D touchscreen neighbor hints encoded as a JSON
/// array of `[{"key": "i", "cost": 0.25}, ...]` (`DES-359 §4.2`).
///
/// # Safety
///
/// `engine` must be valid; `neighbors_json` may be null or a valid NUL-terminated UTF-8 JSON
/// string. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_key_with_neighbors_json(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    ascii_char: u8,
    key_code: u16,
    shift: bool,
    has_command_or_ctrl: bool,
    secure_input: bool,
    neighbors_json: *const c_char,
) -> *mut c_char {
    if engine.is_null() {
        return std::ptr::null_mut();
    }
    let hint = if neighbors_json.is_null() {
        TouchKeyHint::default()
    } else {
        // SAFETY: Caller guarantees valid NUL-terminated UTF-8 C string when non-null.
        let raw = unsafe { CStr::from_ptr(neighbors_json) }.to_string_lossy();
        parse_touch_neighbors_json(&raw)
    };
    // SAFETY: `engine` is valid and non-null.
    let eng = unsafe { &mut *engine };
    let resp = eng.inner.process_key_with_touch_hint(
        session_id,
        KeyEvent {
            ascii_char,
            key_code,
            shift,
            has_command_or_ctrl,
            secure_input,
        },
        hint,
        current_epoch_secs(),
    );
    encode_json(&resp)
}

/// Flushes transient caches and trims `SQLite` page caches on OS memory warnings (iOS Jetsam
/// headroom safeguard).
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_memory_warning(engine: *mut ChimeEngineHandle) {
    if !engine.is_null() {
        // SAFETY: `engine` is valid and non-null.
        let eng = unsafe { &mut *engine };
        eng.inner.handle_memory_warning();
    }
}

/// Selects candidate `index` (0-based on active page) and returns a newly allocated JSON snapshot.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_select_candidate(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    index: usize,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.select_candidate(session_id, index, current_epoch_secs()))
        })
    }
}

/// Selects candidate `global_index` (0-based across all ranked candidates) and returns a newly
/// allocated JSON `EngineResponse` snapshot.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_select_candidate_global(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    global_index: usize,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.select_candidate_global(
                session_id,
                global_index,
                current_epoch_secs(),
            ))
        })
    }
}

/// Returns a newly allocated JSON `CandidateSliceResponse` covering `offset..offset+limit` of the
/// session's ranked candidate list without mutating page state.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_candidates_slice(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    offset: usize,
    limit: usize,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.candidates_slice(session_id, offset, limit))
        })
    }
}

/// Demotes or removes a learned candidate at `global_index` and returns a refreshed JSON
/// `EngineResponse` snapshot.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_demote_candidate_global(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    global_index: usize,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.demote_candidate_global(
                session_id,
                global_index,
                current_epoch_secs(),
            ))
        })
    }
}

/// Replaces the session's raw composing buffer (e.g. inserting `'` syllable splits or truncating
/// back to an earlier syllable) and returns a refreshed JSON `EngineResponse` snapshot.
///
/// # Safety
///
/// `engine` must be valid and `raw_utf8` must be null or a valid NUL-terminated UTF-8 string.
/// Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_edit_preedit_raw(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    raw_utf8: *const c_char,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let raw = if raw_utf8.is_null() {
                std::borrow::Cow::Borrowed("")
            } else {
                CStr::from_ptr(raw_utf8).to_string_lossy()
            };
            encode_json(&eng.edit_preedit_raw(session_id, &raw, current_epoch_secs()))
        })
    }
}

/// Polls completed asynchronous Stage-2 neural reranks. Returns null if no update is ready,
/// or a JSON `EngineResponse` string if `session_id`'s candidates were updated.
///
/// # Safety
///
/// `engine` must be valid. Non-null return must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_poll_async_rerank(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            eng.poll_async_rerank(session_id)
                .map_or(std::ptr::null_mut(), |resp| encode_json(&resp))
        })
    }
}

/// Returns a JSON snapshot of runtime diagnostic counters (`freeze_window_triggered`,
/// `commit_stage1_under_80ms_rule`, `tier2_changed_top1`, `tier2_displayed`, etc.) for
/// flight-recorder diagnostics (`clade:RFC-64` M0.7).
///
/// # Safety
///
/// `engine` must be valid. Non-null return must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_runtime_counters_json(
    engine: *mut ChimeEngineHandle,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.runtime_counters())
        })
    }
}

/// Returns `true` while `session_id` still has pending asynchronous Route A or Phase-2 Tier-2
/// neural work for its current generation so macOS polling continues until Tier-2 lands
/// (`clade:RFC-64` M1.3).
///
/// # Safety
///
/// `engine` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_has_pending_async_work(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> bool {
    // SAFETY: Caller contract.
    unsafe { with_engine_ref(engine, false, |eng| eng.has_pending_async_work(session_id)) }
}

/// C callback used by [`chime_session_rescore_guided`] to score a batch of candidate prefixes or
/// full sentences on an external accelerator (such as iOS `CoreML` Apple Neural Engine).
///
/// The callback writes `candidate_count` additive log-likelihood scores into `out_scores` and
/// returns `true` on success or `false` on degradation/cancellation.
pub type ChimeExternalBatchScorerFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    left_context: *const c_char,
    candidates: *const *const c_char,
    candidate_count: usize,
    out_scores: *mut f32,
) -> bool;

struct CallbackNeuralReranker {
    ctx: *mut c_void,
    scorer_fn: ChimeExternalBatchScorerFn,
}

impl std::fmt::Debug for CallbackNeuralReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallbackNeuralReranker").finish()
    }
}

// SAFETY: `CallbackNeuralReranker` is exclusively used synchronously within the duration of a
// single `chime_session_rescore_guided` call on the caller's thread and never escapes.
unsafe impl Send for CallbackNeuralReranker {}
// SAFETY: Same synchronous single-thread lifetime invariant as `Send`.
unsafe impl Sync for CallbackNeuralReranker {}

impl CallbackNeuralReranker {
    fn invoke_batch(&self, left_context: &str, candidates: &[Candidate]) -> Vec<f32> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let Ok(c_left) = CString::new(left_context.replace('\0', "")) else {
            return vec![0.0; candidates.len()];
        };
        let c_cands: Vec<CString> = candidates
            .iter()
            .map(|c| CString::new(c.text.replace('\0', "")).unwrap_or_else(|_| CString::default()))
            .collect();
        let ptrs: Vec<*const c_char> = c_cands.iter().map(|s| s.as_ptr()).collect();
        let mut out = vec![0.0_f32; candidates.len()];
        // SAFETY: All CString buffers and `out` remain live and valid for the duration of the
        // synchronous callback invocation.
        let ok = unsafe {
            (self.scorer_fn)(
                self.ctx,
                c_left.as_ptr(),
                ptrs.as_ptr(),
                ptrs.len(),
                out.as_mut_ptr(),
            )
        };
        if ok {
            for v in &mut out {
                if !v.is_finite() {
                    *v = 0.0;
                }
            }
            out
        } else {
            vec![0.0; candidates.len()]
        }
    }
}

impl NeuralReranker for CallbackNeuralReranker {
    fn score_batch(
        &self,
        left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.invoke_batch(left_context, candidates)
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.invoke_batch(left_context, candidates)
    }
}

/// Synchronously re-decodes an active composing session with an external batch scorer callback
/// (for example iOS `CoreMLMicroReranker` on ANE) to enable mid-sentence open-prefix beam
/// guidance, full-sentence reranking, and `{的, 地, 得}` polish (`RES-150 Wave 11c`).
///
/// Returns `NULL` if `generation_id` is stale, `scorer_fn` is null, or the session is not
/// eligible. Non-null return must be freed via [`chime_string_free`].
///
/// # Safety
///
/// `engine` must be valid, and `scorer_ctx` must remain valid for all synchronous invocations of
/// `scorer_fn` before this function returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_session_rescore_guided(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    generation_id: u64,
    scorer_ctx: *mut c_void,
    scorer_fn: Option<ChimeExternalBatchScorerFn>,
) -> *mut c_char {
    let Some(scorer_fn) = scorer_fn else {
        return std::ptr::null_mut();
    };
    let reranker: Arc<dyn NeuralReranker> = Arc::new(CallbackNeuralReranker {
        ctx: scorer_ctx,
        scorer_fn,
    });
    // SAFETY: Caller contract guarantees `engine` and `scorer_ctx` are valid for this call.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            eng.rescore_session_with_external_reranker(
                session_id,
                generation_id,
                &reranker,
                current_epoch_secs(),
            )
            .map_or(std::ptr::null_mut(), |resp| encode_json(&resp))
        })
    }
}

/// Imports an external dictionary or `.imepack` path and hot-mounts it. Returns imported count, or
/// `-1` on error.
///
/// # Safety
///
/// `engine` and `asset_path` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_import_asset(
    engine: *mut ChimeEngineHandle,
    asset_path: *const c_char,
) -> i64 {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, -1, |eng| {
            let Some(path) = opt_cstr_to_path(asset_path) else {
                return -1;
            };
            eng.import_external_asset(&path)
                .ok()
                .and_then(|n| i64::try_from(n).ok())
                .unwrap_or(-1)
        })
    }
}

/// Removes an installed `.imepack` cartridge by slug (`"classics-poetry"`, `"tech-developer"`, …)
/// and hot-reloads active lexicons and `LoRA` adapters.
///
/// # Safety
///
/// `engine` and `pack_id` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_remove_pack(
    engine: *mut ChimeEngineHandle,
    pack_id: *const c_char,
) -> bool {
    if pack_id.is_null() {
        return false;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, false, |eng| {
            let slug = CStr::from_ptr(pack_id).to_string_lossy();
            eng.remove_installed_pack(&slug)
        })
    }
}

/// Reloads `config.toml`, dictionaries, and neural models from disk.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_reload_assets(engine: *mut ChimeEngineHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), ChimeEngine::reload_assets);
    }
}

/// Clears all learned personal word habits and negative feedback from RAM and `SQLite`.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_clear_user_habits(engine: *mut ChimeEngineHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), ChimeEngine::clear_user_habits);
    }
}

/// Exports a privacy-safe `.chimesync` JSON snapshot of personal habits, bigrams, app affinities,
/// and negative overrides (excluding raw logs and voice recordings).
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_export_user_sync_json(
    engine: *mut ChimeEngineHandle,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.export_user_sync_snapshot())
        })
    }
}

/// Idempotently merges a `.chimesync` JSON snapshot into RAM and `SQLite`, returning a JSON
/// `UserSyncImportReport` (or `NULL` on parse/DB error).
///
/// # Safety
///
/// `engine` and `sync_json` must be valid pointers. Returned string must be freed via
/// [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_import_user_sync_json(
    engine: *mut ChimeEngineHandle,
    sync_json: *const c_char,
) -> *mut c_char {
    if sync_json.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let raw = CStr::from_ptr(sync_json).to_string_lossy();
            let Ok(snapshot) = serde_json::from_str::<chime_core::UserSyncSnapshot>(&raw) else {
                return std::ptr::null_mut();
            };
            match eng.import_user_sync_snapshot(snapshot) {
                Ok(report) => encode_json(&report),
                Err(_) => std::ptr::null_mut(),
            }
        })
    }
}

/// Reloads personal habits from `SQLite` WAL into RAM after cross-process `.chimesync` import.
///
/// # Safety
///
/// `engine` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_reload_user_habits(engine: *mut ChimeEngineHandle) -> bool {
    // SAFETY: Caller contract.
    unsafe { with_engine_mut(engine, false, |eng| eng.reload_user_habits().is_ok()) }
}

/// Serializes the active [`ChimeConfig`] as JSON for the `SwiftUI` Settings window.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_get_config_json(engine: *mut ChimeEngineHandle) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            encode_json(eng.config())
        })
    }
}

/// Updates and saves [`ChimeConfig`] from a JSON string emitted by the `SwiftUI` Settings window.
///
/// # Safety
///
/// `engine` and `config_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_set_config_json(
    engine: *mut ChimeEngineHandle,
    config_json: *const c_char,
) -> bool {
    if config_json.is_null() {
        return false;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, false, |eng| {
            let raw = CStr::from_ptr(config_json).to_string_lossy();
            let Ok(new_cfg) = serde_json::from_str::<ChimeConfig>(&raw) else {
                return false;
            };
            eng.update_config(new_cfg).is_ok()
        })
    }
}

/// Returns live [`chime_core::EngineStatus`] diagnostics as JSON.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_get_status_json(engine: *mut ChimeEngineHandle) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.status())
        })
    }
}

/// Ingests sanitized, RAM-only live screen/window/clipboard text into the shared cross-modal
/// entity bus feeding BOTH Keyboard (Stage-1 + Route A) and Voice (`PhoneticRAG` + Pass 1).
///
/// # Safety
///
/// `engine` must be valid; `text` must be a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_ingest_live_context_text(
    engine: *mut ChimeEngineHandle,
    text: *const c_char,
) -> usize {
    if text.is_null() {
        return 0;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, 0, |eng| {
            let s = CStr::from_ptr(text).to_string_lossy();
            eng.ingest_live_context_text(&s)
        })
    }
}

/// Clears all RAM-only live screen/window/clipboard entities immediately.
///
/// # Safety
///
/// `engine` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_clear_live_context(engine: *mut ChimeEngineHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), ChimeEngine::clear_live_context);
    }
}

/// Builds a read-only context & personal-entity biasing prompt for offline `Qwen3-ASR-0.6B`,
/// incorporating high-surprisal entities from both `user_store` and optional `surrounding_text`.
///
/// # Safety
///
/// `engine` must be valid; `surrounding_text` may be null or a valid NUL-terminated UTF-8 string.
/// Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_bias_prompt(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    surrounding_text: *const c_char,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            let surrounding = if surrounding_text.is_null() {
                std::borrow::Cow::Borrowed("")
            } else {
                CStr::from_ptr(surrounding_text).to_string_lossy()
            };
            let prompt =
                eng.voice_bias_prompt_with_context(session_id, &surrounding, current_epoch_secs());
            to_c_string(&prompt)
        })
    }
}

/// Applies user custom fillers and optional `BI-12L` contextual polishing to a finalized voice
/// transcript. When `native_written` is true, legacy hardcoded filler-pruning rules are bypassed.
///
/// # Safety
///
/// `engine` must be valid; `transcript` must be a valid NUL-terminated UTF-8 string. Returned
/// string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_polish_transcript(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    transcript: *const c_char,
    native_written: bool,
) -> *mut c_char {
    if transcript.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let text = CStr::from_ptr(transcript).to_string_lossy();
            let polished = eng.polish_voice_transcript_ex(session_id, &text, native_written);
            to_c_string(&polished)
        })
    }
}

/// Records a finalized voice commit into the session's rolling context and short-window keyboard
/// correction tracker.
///
/// # Safety
///
/// `engine` must be valid; `committed` must be a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_record_commit(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    committed: *const c_char,
) {
    if committed.is_null() {
        return;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let text = CStr::from_ptr(committed).to_string_lossy();
            eng.record_voice_commit(session_id, &text, current_epoch_secs());
        });
    }
}

/// Records an explicit voice repair (`[REPLACE]` or Selection-as-Replace), diff-extracting the
/// corrected entity directly into personal context-biasing memory.
///
/// # Safety
///
/// `engine` must be valid; `old_text` and `new_text` must be valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_record_correction(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    old_text: *const c_char,
    new_text: *const c_char,
) {
    if old_text.is_null() || new_text.is_null() {
        return;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let old_s = CStr::from_ptr(old_text).to_string_lossy();
            let new_s = CStr::from_ptr(new_text).to_string_lossy();
            let _ = eng.record_voice_correction(session_id, &old_s, &new_s, current_epoch_secs());
        });
    }
}

/// Records a structured voice flight-recorder debug event (`voice_debug_log` + `input_timeline`)
/// in local `SQLite` (`user_store.db`).
///
/// # Safety
///
/// `engine` must be valid; `payload_json` must be a valid NUL-terminated UTF-8 JSON string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_record_debug_event(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    payload_json: *const c_char,
) {
    if payload_json.is_null() {
        return;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let json_s = CStr::from_ptr(payload_json).to_string_lossy();
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
            eng.record_voice_debug_event_json(session_id, &json_s, now_ms);
        });
    }
}

/// Returns a 26-bit lowercase ASCII bitmask (`bit 0 = 'a' .. bit 25 = 'z'`) of keys that can
/// validly continue `session_id`'s trailing syllable (`DES-370 §1.1`).
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_valid_next_pinyin_keys(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> u32 {
    if engine.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `engine` is valid when non-null.
    let eng = unsafe { &*engine };
    eng.inner.valid_next_pinyin_keys(session_id)
}

/// Runs the isolated offline MLX selection-rewrite worker (`Chime --rewrite-worker`, `DES-370
/// §2.1`) in default resident mode (`idle_timeout_secs = 0`).
#[unsafe(no_mangle)]
pub extern "C" fn chime_rewrite_worker_main() -> i32 {
    chime_rewrite_worker_main_with_timeout(0)
}

/// Runs the isolated offline MLX selection-rewrite worker (`Chime --rewrite-worker`) with a
/// configurable idle auto-exit timeout (`0` = stay resident forever; `> 0` = exit cleanly after
/// that many seconds of inactivity; `clade:DES-409`).
#[unsafe(no_mangle)]
pub extern "C" fn chime_rewrite_worker_main_with_timeout(idle_timeout_secs: u64) -> i32 {
    #[cfg(feature = "rewrite-mlx")]
    {
        chime_rewrite::run_worker_main_with_idle_timeout(idle_timeout_secs)
    }
    #[cfg(not(feature = "rewrite-mlx"))]
    {
        let _ = idle_timeout_secs;
        1
    }
}

/// Classifies whether `(selected_text, spoken_utterance)` should route to offline voice rewrite
/// (`1`) or classic Selection-as-Replace (`0`) (`DES-370 §2.2`).
///
/// # Safety
///
/// `selected_text` and `spoken_utterance` must be null or valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_classify_selection_intent(
    selected_text: *const c_char,
    spoken_utterance: *const c_char,
    explicit_rewrite: bool,
) -> i32 {
    #[cfg(feature = "rewrite-mlx")]
    {
        if selected_text.is_null() || spoken_utterance.is_null() {
            return i32::from(explicit_rewrite);
        }
        // SAFETY: Caller guarantees valid NUL-terminated UTF-8 strings when non-null.
        let sel = unsafe { CStr::from_ptr(selected_text) }.to_string_lossy();
        // SAFETY: Caller guarantees valid NUL-terminated UTF-8 strings when non-null.
        let utt = unsafe { CStr::from_ptr(spoken_utterance) }.to_string_lossy();
        if explicit_rewrite {
            return 1;
        }
        if sel.trim().is_empty() || utt.trim().is_empty() {
            return 0;
        }
        // Prefer the shared resident `Qwen3-1.7B` 1-token Selection Intent Gate (`~25 ms`) over
        // `rewrite-worker.sock`; fall back only when no rewrite worker is running.
        if let Some(is_cmd) = chime_rewrite::try_remote_selection_intent_gate(&sel, &utt) {
            return i32::from(is_cmd);
        }
        match chime_rewrite::classify_selection_intent(&sel, &utt, false) {
            chime_rewrite::SelectionIntent::Rewrite { .. } => 1,
            chime_rewrite::SelectionIntent::DirectReplace => 0,
        }
    }
    #[cfg(not(feature = "rewrite-mlx"))]
    {
        let _ = (selected_text, spoken_utterance);
        i32::from(explicit_rewrite)
    }
}

/// Applies Chime's canonical Rust offline voice transcript polishing pipeline (`postprocess` +
/// `deliver_hygiene` + CJK/Latin spacing) so macOS and iOS share one single source of truth with
/// zero duplicated regex logic.
///
/// Caller must free the returned pointer with [`chime_string_free`].
///
/// # Safety
///
/// `raw_text` and `output_style` must be null or valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_polish_text(
    raw_text: *const c_char,
    output_style: *const c_char,
    pangu_spacing: bool,
) -> *mut c_char {
    if raw_text.is_null() {
        return to_c_string("");
    }
    // SAFETY: Caller guarantees valid NUL-terminated UTF-8 string when non-null.
    let raw = unsafe { CStr::from_ptr(raw_text) }.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return to_c_string("");
    }
    let style_str = if output_style.is_null() {
        "light_clean".to_string()
    } else {
        // SAFETY: Caller guarantees valid NUL-terminated UTF-8 string when non-null.
        unsafe { CStr::from_ptr(output_style) }
            .to_string_lossy()
            .into_owned()
    };

    #[cfg(feature = "voice-mlx")]
    {
        let style = chime_voice::VoiceOutputStyle::from_config_str(&style_str);
        let final_text = chime_voice::polish_voice_transcript(trimmed, style, pangu_spacing);
        to_c_string(&final_text)
    }
    #[cfg(not(feature = "voice-mlx"))]
    {
        let _ = (style_str, pangu_spacing);
        to_c_string(trimmed)
    }
}

/// Frees a C string returned by any `chime_*` FFI function.
///
/// # Safety
///
/// `ptr` must be null or a pointer previously returned by `chime_*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        ffi_guard((), || {
            // SAFETY: `ptr` was allocated via `CString::into_raw`.
            unsafe {
                drop(CString::from_raw(ptr));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_2d_touch_neighbors_json_safely() {
        let hint = parse_touch_neighbors_json(
            r#"[{"key":"i","cost":0.22},{"key":112,"cost":0.75},{"key":"invalid","cost":0.1}]"#,
        );
        assert_eq!(hint.neighbors.len(), 2);
        assert_eq!(hint.neighbors[0].key, b'i');
        assert!((hint.neighbors[0].cost - 0.22).abs() < 1e-4);
        assert_eq!(hint.neighbors[1].key, b'p');
        assert!((hint.neighbors[1].cost - 0.75).abs() < 1e-4);

        let empty = parse_touch_neighbors_json("not-json");
        assert!(empty.neighbors.is_empty());
    }

    unsafe extern "C" fn mock_guided_scorer(
        ctx: *mut c_void,
        _left_context: *const c_char,
        candidates: *const *const c_char,
        candidate_count: usize,
        out_scores: *mut f32,
    ) -> bool {
        if !ctx.is_null() {
            // SAFETY: Test passes a valid `&mut usize` counter.
            let calls = unsafe { &mut *ctx.cast::<usize>() };
            *calls += 1;
        }
        for i in 0..candidate_count {
            // SAFETY: `candidates` and `out_scores` have `candidate_count` elements.
            let ptr = unsafe { *candidates.add(i) };
            let text = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
            let score = if text.contains('得') { 4.0 } else { 0.0 };
            unsafe {
                *out_scores.add(i) = score;
            }
        }
        true
    }

    #[test]
    fn test_guided_rescore_ffi_respects_generation_and_invokes_callback()
    -> Result<(), Box<dyn std::error::Error>> {
        let engine = chime_engine_new();
        assert!(!engine.is_null());
        let bundle = CString::new("app.tyrchen.chime.ios")?;
        // SAFETY: Valid engine and C string.
        let sid = unsafe { chime_session_create(engine, bundle.as_ptr()) };
        assert_ne!(sid, 0);

        let mut last_gen = 0u64;
        for ch in b"wode" {
            // SAFETY: Valid engine and session id.
            let ptr = unsafe { chime_process_key(engine, sid, *ch, 0, false, false, false) };
            assert!(!ptr.is_null());
            let json = unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
            unsafe { chime_string_free(ptr) };
            let resp: EngineResponse = serde_json::from_str(&json)?;
            last_gen = resp.generation_id;
        }
        assert!(last_gen > 0);

        // Stale generation returns NULL without invoking callback.
        let mut call_count = 0usize;
        // SAFETY: Valid engine, session id, and callback context.
        let stale = unsafe {
            chime_session_rescore_guided(
                engine,
                sid,
                last_gen.saturating_sub(1),
                (&raw mut call_count).cast::<c_void>(),
                Some(mock_guided_scorer),
            )
        };
        assert!(stale.is_null());
        assert_eq!(call_count, 0);

        // Current generation invokes callback and returns valid JSON snapshot.
        // SAFETY: Valid engine, session id, and callback context.
        let fresh = unsafe {
            chime_session_rescore_guided(
                engine,
                sid,
                last_gen,
                (&raw mut call_count).cast::<c_void>(),
                Some(mock_guided_scorer),
            )
        };
        assert!(!fresh.is_null());
        assert!(call_count >= 1);
        let json = unsafe { CStr::from_ptr(fresh) }
            .to_string_lossy()
            .into_owned();
        unsafe { chime_string_free(fresh) };
        let resp: EngineResponse = serde_json::from_str(&json)?;
        assert!(
            resp.candidates
                .first()
                .is_some_and(|c| c.text.contains('得'))
        );

        // SAFETY: Clean up test engine.
        unsafe { chime_engine_free(engine) };
        Ok(())
    }

    unsafe extern "C" fn noop_wake_cb(_ctx: *mut c_void) {}

    #[test]
    fn rfc64_p5_ffi_fuzz_json_and_null_safety() -> Result<(), Box<dyn std::error::Error>> {
        let engine = chime_engine_new();
        assert!(!engine.is_null());

        // Null-engine / null-string safety across FFI boundaries.
        unsafe {
            chime_sync_context_ex(std::ptr::null_mut(), 0, std::ptr::null(), std::ptr::null());
            chime_register_async_wake_callback(engine, std::ptr::null_mut(), Some(noop_wake_cb));
            chime_register_async_wake_callback(engine, std::ptr::null_mut(), None);
        }

        let bundle = CString::new("app.tyrchen.chime.fuzz")?;
        let sid = unsafe { chime_session_create(engine, bundle.as_ptr()) };
        assert_ne!(sid, 0);

        let left = CString::new("前面有一段上下文")?;
        let right = CString::new("后面还有文本")?;
        unsafe {
            chime_sync_context_ex(engine, sid, left.as_ptr(), right.as_ptr());
            chime_sync_context_ex(engine, sid, std::ptr::null(), std::ptr::null());
        }

        // Malformed / adversarial JSON must return false or safe error JSON without panicking.
        for bad in [
            "",
            "{",
            "[]",
            "null",
            "{\"unknown_field\": 123}",
            "{\"page_size\": -999999999999999999999}",
        ] {
            let cstr = CString::new(bad)?;
            let ok = unsafe { chime_set_config_json(engine, cstr.as_ptr()) };
            let _ = ok;
            let sync_ptr = unsafe { chime_import_user_sync_json(engine, cstr.as_ptr()) };
            if !sync_ptr.is_null() {
                unsafe { chime_string_free(sync_ptr) };
            }
        }

        let counters_ptr = unsafe { chime_runtime_counters_json(engine) };
        assert!(!counters_ptr.is_null());
        let counters_json = unsafe { CStr::from_ptr(counters_ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { chime_string_free(counters_ptr) };
        let parsed: serde_json::Value = serde_json::from_str(&counters_json)?;
        assert!(parsed.get("freeze_window_triggered").is_some());

        // Fuzz arbitrary ASCII bytes and key codes through `chime_process_key`.
        for b in [0u8, b'a', b'z', b' ', b'\'', b'1', 0x7F, 0xFF] {
            let ptr = unsafe { chime_process_key(engine, sid, b, 0, false, false, false) };
            assert!(!ptr.is_null());
            unsafe { chime_string_free(ptr) };
        }

        unsafe { chime_engine_free(engine) };
        Ok(())
    }
}
