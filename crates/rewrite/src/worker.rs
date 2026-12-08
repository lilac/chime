//! Isolated `Chime --rewrite-worker` NDJSON stdin/stdout subprocess loop.
//!
//! Runs the local MLX Qwen3 Instruct model completely out-of-process from the IMK daemon:
//! - Background stdin reader thread immediately triggers an atomic cancel generation counter so an
//!   in-flight rewrite aborts on the very next token without stalling on IPC.
//! - Automatic **60-second idle exit** returns 100% of Metal unified memory back to macOS.

use std::{
    fs,
    io::{self, BufRead, Write},
    os::unix::{
        fs::PermissionsExt,
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::Duration,
};

use serde::{Deserialize, Serialize};

use crate::{
    RewriteError,
    model::{Qwen3RewriteModel, SamplingConfig, VoiceRepairDecision},
    prompt::FollowUpTurn,
};

/// Default idle residency timeout (`150` seconds, strictly >= `--voice-worker`'s `120` s so the
/// single 1.7B owner never exits while voice dictation is still warm; `clade:RFC-64` M4.1).
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 150;

/// NDJSON commands sent by the host IME to `Chime --rewrite-worker` over `stdin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InboundRewriteCommand {
    /// Loads (or reuses if already resident) the Qwen3 Instruct model directory.
    Load {
        /// Path to the rewrite model pack directory.
        model_dir: String,
    },
    /// Runs streaming text rewriting for `selected_text` under `instruction`.
    Rewrite {
        /// Monotonic host request ID echoed on every outbound event.
        request_id: u64,
        /// Selected text captured from the host application.
        selected_text: String,
        /// Spoken or follow-up rewrite instruction.
        instruction: String,
        /// Optional prior follow-up turns for iterative refinement.
        #[serde(default)]
        follow_up_history: Vec<FollowUpTurn>,
    },
    /// Immediately cancels an active rewrite generation without shutting down the warm worker.
    Cancel {
        /// Request ID to cancel (`0` cancels any active request).
        request_id: u64,
    },
    /// Dynamically updates the worker's idle auto-exit timeout (`0` = stay resident forever;
    /// `> 0` = exit cleanly after that many seconds of inactivity).
    SetIdleTimeout {
        /// Idle timeout in seconds (`0` disables idle auto-exit).
        idle_timeout_secs: u64,
    },
    /// Gracefully exits the worker subprocess so macOS reclaims all unified memory immediately.
    Shutdown,
}

/// NDJSON events emitted by `Chime --rewrite-worker` back to the host IME over `stdout`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutboundRewriteEvent {
    /// Model directory is loaded and ready to serve rewrite requests.
    Ready {
        /// Loaded model directory path.
        model_dir: String,
    },
    /// Incremental streaming UTF-8 delta emitted during autoregressive decoding.
    Delta {
        /// Request ID echoed from [`InboundRewriteCommand::Rewrite`].
        request_id: u64,
        /// Incremental UTF-8 text chunk.
        text: String,
        /// Cumulative generated tokens so far.
        tokens_generated: usize,
    },
    /// Completed rewrite response with cleaned text and latency telemetry.
    Done {
        /// Request ID echoed from [`InboundRewriteCommand::Rewrite`].
        request_id: u64,
        /// Cleaned rewritten text after conversational-wrapper stripping.
        final_text: String,
        /// Total generated tokens.
        tokens_generated: usize,
        /// Time to first token in milliseconds.
        ttft_ms: u64,
        /// Total end-to-end generation time in milliseconds.
        total_ms: u64,
    },
    /// Active request was cancelled via [`InboundRewriteCommand::Cancel`].
    Cancelled {
        /// Cancelled request ID.
        request_id: u64,
    },
    /// Error loading the model, parsing a command, or executing inference.
    Error {
        /// Associated request ID (`0` for load/transport-level errors).
        request_id: u64,
        /// Human-readable error message.
        message: String,
    },
}

/// Single-line NDJSON RPC request sent by `Chime --voice-worker` to a warm resident
/// `Chime --rewrite-worker` over a per-user `0600` Unix domain socket so BOTH workers share ONE
/// resident `Qwen3-1.7B` model + Prompt KV Prefix Cache (saving `~950 MB` unified memory).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceRepairRpcRequest {
    /// Raw Pass-1 draft utterance (or spoken utterance for selection-intent classification).
    pub draft: String,
    /// Optional immediately preceding committed utterance for cross-sentence correction.
    #[serde(default)]
    pub prev_commit: Option<String>,
    /// Optional highlighted selection text. When present and non-empty, runs the 1-token
    /// Selection Intent Gate (`COMMAND` vs `INSERT`) instead of voice self-repair.
    #[serde(default)]
    pub selected_text: Option<String>,
    /// Retrieved domain/RAG spellings (or clean L1 screen context terms for Stage 2B unified
    /// polish).
    #[serde(default)]
    pub rag_hits: Vec<String>,
    /// When `true`, requests Stage 2B Unified Speculative Voice Polish (`POLISH:` / `REPLACE:` /
    /// `CANCEL`) if the loaded `LoRA` declares `supports_unified_polish: true`.
    #[serde(default)]
    pub unified_polish: bool,
    /// Optional read-only per-app rolling discourse history (`[HISTORY]`) consumed by `v13+`
    /// models with `supports_history_context: true`.
    #[serde(default)]
    pub history: Option<String>,
    /// When `true`, marks a low-priority speculative background pre-polish request that may be
    /// preempted by an incoming final utterance request (`clade:RFC-64` M4.1).
    #[serde(default)]
    pub is_prepolish: bool,
}

/// Single-line NDJSON RPC reply returned by `Chime --rewrite-worker` for [`VoiceRepairRpcRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceRepairRpcResponse {
    /// `true` when the resident model carries a `supports_self_repair_gate` `LoRA`.
    pub supported: bool,
    /// Repaired utterance text when `EDIT:` or `REPLACE:` fired; `None` on `KEEP`.
    pub repaired: Option<String>,
    /// `true` when `repaired` replaces `prev_commit` (`REPLACE:`), `false` for `EDIT:`.
    pub replace_prev: bool,
    /// `true` when the speaker asked to abort/discard the entire utterance (`CANCEL`).
    #[serde(default)]
    pub cancel: bool,
    /// Populated when `selected_text` was sent: `Some(true)` for `COMMAND` (rewrite),
    /// `Some(false)` for `INSERT` (direct replace).
    #[serde(default)]
    pub is_command: Option<bool>,
    /// Time to first token in milliseconds.
    pub ttft_ms: u64,
    /// End-to-end gate latency in milliseconds.
    pub total_ms: u64,
}

/// Returns the per-user Unix domain socket path for sharing a resident `Chime --rewrite-worker`.
#[must_use]
pub fn default_repair_socket_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join("Library/Application Support/Chime")
            .join("rewrite-worker.sock"),
    )
}

/// Attempts a fast (`< 0.1 ms` IPC) voice self-repair gate RPC against an already-running
/// `Chime --rewrite-worker` socket. Returns `None` immediately if no rewrite worker is resident.
#[must_use]
pub fn try_remote_voice_repair_gate(
    draft: &str,
    prev_commit: Option<&str>,
    rag_hits: &[String],
) -> Option<VoiceRepairRpcResponse> {
    let sock_path = default_repair_socket_path()?;
    try_remote_voice_repair_gate_at(&sock_path, draft, prev_commit, rag_hits)
}

/// Attempts a fast (`< 0.1 ms` IPC) Stage 2B Unified Speculative Voice Polish RPC against an
/// already-running `Chime --rewrite-worker` socket. Returns `None` if no rewrite worker is
/// resident; returns `supported: false` if the loaded `LoRA` does not declare
/// `supports_unified_polish: true`.
#[must_use]
pub fn try_remote_voice_unified_polish(
    draft: &str,
    ctx_terms: &[String],
    prev_commit: Option<&str>,
) -> Option<VoiceRepairRpcResponse> {
    try_remote_voice_unified_polish_with_history(draft, ctx_terms, prev_commit, None)
}

/// Attempts a fast (`< 0.1 ms` IPC) Stage 2B Unified Speculative Voice Polish RPC with optional
/// read-only `[HISTORY]` session context.
#[must_use]
pub fn try_remote_voice_unified_polish_with_history(
    draft: &str,
    ctx_terms: &[String],
    prev_commit: Option<&str>,
    history: Option<&str>,
) -> Option<VoiceRepairRpcResponse> {
    let sock_path = default_repair_socket_path()?;
    let req = VoiceRepairRpcRequest {
        draft: draft.to_string(),
        prev_commit: prev_commit.map(str::to_string),
        selected_text: None,
        rag_hits: ctx_terms.to_vec(),
        unified_polish: true,
        history: history.map(str::to_string),
        is_prepolish: false,
    };
    send_rpc_request(&sock_path, &req)
}

/// Low-priority background sentence pre-polish variant of
/// [`try_remote_voice_unified_polish_with_history`] that can be preempted by final utterance
/// requests (`clade:RFC-64` M4.1).
#[must_use]
pub fn try_remote_voice_unified_prepolish_with_history(
    draft: &str,
    ctx_terms: &[String],
    history: Option<&str>,
) -> Option<VoiceRepairRpcResponse> {
    let sock_path = default_repair_socket_path()?;
    let req = VoiceRepairRpcRequest {
        draft: draft.to_string(),
        prev_commit: None,
        selected_text: None,
        rag_hits: ctx_terms.to_vec(),
        unified_polish: true,
        history: history.map(str::to_string),
        is_prepolish: true,
    };
    send_rpc_request(&sock_path, &req)
}

/// Attempts a fast (`< 25 ms` total) 1-token Selection Intent Gate (`COMMAND` vs `INSERT`) RPC
/// against an already-running `Chime --rewrite-worker` socket. Returns `None` if no rewrite worker
/// is resident or the loaded `LoRA` does not support the gate.
#[must_use]
pub fn try_remote_selection_intent_gate(
    selected_text: &str,
    spoken_utterance: &str,
) -> Option<bool> {
    let sock_path = default_repair_socket_path()?;
    let resp = try_remote_selection_intent_gate_at(&sock_path, selected_text, spoken_utterance)?;
    if resp.supported {
        resp.is_command
    } else {
        None
    }
}

fn try_remote_selection_intent_gate_at(
    sock_path: &Path,
    selected_text: &str,
    spoken_utterance: &str,
) -> Option<VoiceRepairRpcResponse> {
    let req = VoiceRepairRpcRequest {
        draft: spoken_utterance.to_string(),
        prev_commit: None,
        selected_text: Some(selected_text.to_string()),
        rag_hits: Vec::new(),
        unified_polish: false,
        history: None,
        is_prepolish: false,
    };
    send_rpc_request(sock_path, &req)
}

fn try_remote_voice_repair_gate_at(
    sock_path: &Path,
    draft: &str,
    prev_commit: Option<&str>,
    rag_hits: &[String],
) -> Option<VoiceRepairRpcResponse> {
    let req = VoiceRepairRpcRequest {
        draft: draft.to_string(),
        prev_commit: prev_commit.map(str::to_string),
        selected_text: None,
        rag_hits: rag_hits.to_vec(),
        unified_polish: false,
        history: None,
        is_prepolish: false,
    };
    send_rpc_request(sock_path, &req)
}

fn send_rpc_request(
    sock_path: &Path,
    req: &VoiceRepairRpcRequest,
) -> Option<VoiceRepairRpcResponse> {
    let mut stream = UnixStream::connect(sock_path).ok()?;
    let timeout = Duration::from_millis(1200);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let mut line = serde_json::to_string(req).ok()?;
    line.push('\n');
    stream.write_all(line.as_bytes()).ok()?;
    stream.flush().ok()?;
    let mut reader = io::BufReader::new(stream);
    let mut resp_line = String::new();
    let n = reader.read_line(&mut resp_line).ok()?;
    if n == 0 {
        return None;
    }
    serde_json::from_str::<VoiceRepairRpcResponse>(resp_line.trim()).ok()
}

struct SocketCleanupGuard {
    path: PathBuf,
    shutdown: Arc<AtomicBool>,
}

impl Drop for SocketCleanupGuard {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        // Wake blocking `UnixListener::accept()` before unlinking the socket path.
        let _ = UnixStream::connect(&self.path);
        let _ = fs::remove_file(&self.path);
    }
}

enum WorkerInput {
    Command(InboundRewriteCommand),
    SocketRepairGate {
        req: VoiceRepairRpcRequest,
        reply_tx: mpsc::SyncSender<VoiceRepairRpcResponse>,
    },
    ParseError(String),
    Eof,
}

/// Entry point for the isolated `Chime --rewrite-worker` subprocess (default resident mode,
/// `idle_timeout_secs = 0`; see [`run_worker_main_with_idle_timeout`]).
#[must_use]
pub fn run_worker_main() -> i32 {
    run_worker_main_with_idle_timeout(0)
}

/// Entry point for the isolated `Chime --rewrite-worker` subprocess with a configurable idle
/// auto-exit timeout (`0` = stay resident forever; `> 0` = exit cleanly after that many seconds of
/// inactivity so macOS reclaims 100% of Metal unified memory).
#[must_use]
pub fn run_worker_main_with_idle_timeout(idle_timeout_secs: u64) -> i32 {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let idle_timeout = (idle_timeout_secs > 0).then(|| Duration::from_secs(idle_timeout_secs));
    run_worker_loop_with_socket(
        stdin,
        stdout.lock(),
        idle_timeout,
        default_repair_socket_path(),
    )
}

struct WorkerSignals {
    cancel_gen: Arc<AtomicU64>,
    cancelled_req_id: Arc<AtomicU64>,
    shutdown_flag: Arc<AtomicBool>,
}

fn spawn_stdin_reader<R>(
    reader: R,
    signals: &WorkerSignals,
) -> (mpsc::Sender<WorkerInput>, mpsc::Receiver<WorkerInput>)
where
    R: io::Read + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<WorkerInput>();
    let tx_stdin = tx.clone();
    let cancel_gen = Arc::clone(&signals.cancel_gen);
    let cancelled_req = Arc::clone(&signals.cancelled_req_id);
    let shutdown = Arc::clone(&signals.shutdown_flag);

    thread::spawn(move || {
        let buf = io::BufReader::new(reader);
        for line_res in buf.lines() {
            let Ok(line) = line_res else {
                break;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<InboundRewriteCommand>(trimmed) {
                Ok(InboundRewriteCommand::Cancel { request_id }) => {
                    cancelled_req.store(request_id, Ordering::Release);
                    cancel_gen.fetch_add(1, Ordering::AcqRel);
                    let _ = tx_stdin.send(WorkerInput::Command(InboundRewriteCommand::Cancel {
                        request_id,
                    }));
                }
                Ok(InboundRewriteCommand::Shutdown) => {
                    shutdown.store(true, Ordering::Release);
                    cancel_gen.fetch_add(1, Ordering::AcqRel);
                    let _ = tx_stdin.send(WorkerInput::Command(InboundRewriteCommand::Shutdown));
                    return;
                }
                Ok(cmd) => {
                    if matches!(cmd, InboundRewriteCommand::Rewrite { .. }) {
                        cancel_gen.fetch_add(1, Ordering::AcqRel);
                    }
                    if tx_stdin.send(WorkerInput::Command(cmd)).is_err() {
                        return;
                    }
                }
                Err(e) => {
                    let _ = tx_stdin.send(WorkerInput::ParseError(format!(
                        "invalid NDJSON command: {e}"
                    )));
                }
            }
        }
        shutdown.store(true, Ordering::Release);
        cancel_gen.fetch_add(1, Ordering::AcqRel);
        let _ = tx_stdin.send(WorkerInput::Eof);
    });
    (tx, rx)
}

fn spawn_repair_socket_listener(
    sock_path: PathBuf,
    tx: mpsc::Sender<WorkerInput>,
    shutdown: Arc<AtomicBool>,
    final_waiting: Arc<AtomicU64>,
) -> Option<SocketCleanupGuard> {
    if let Some(parent) = sock_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path).ok()?;
    let _ = fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600));
    let guard = SocketCleanupGuard {
        path: sock_path,
        shutdown: Arc::clone(&shutdown),
    };
    thread::spawn(move || {
        // Blocking `accept()` with per-connection worker thread eliminates the 15 ms polling sleep
        // and head-of-line blocking between concurrent pre-polish and final requests
        // (`clade:RFC-64` M4.1).
        for conn in listener.incoming() {
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            let Ok(stream) = conn else {
                continue;
            };
            let tx_conn = tx.clone();
            let final_waiting_conn = Arc::clone(&final_waiting);
            thread::spawn(move || {
                let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                let mut reader = io::BufReader::new(stream);
                let mut line = String::new();
                if reader.read_line(&mut line).is_ok_and(|n| n > 0)
                    && let Ok(req) = serde_json::from_str::<VoiceRepairRpcRequest>(line.trim())
                {
                    let is_final = !req.is_prepolish;
                    if is_final {
                        final_waiting_conn.fetch_add(1, Ordering::AcqRel);
                    }
                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                    if tx_conn
                        .send(WorkerInput::SocketRepairGate { req, reply_tx })
                        .is_ok()
                        && let Ok(resp) = reply_rx.recv_timeout(Duration::from_millis(1150))
                        && let Ok(mut out) = serde_json::to_string(&resp)
                    {
                        out.push('\n');
                        let mut sock = reader.into_inner();
                        let _ = sock.write_all(out.as_bytes());
                        let _ = sock.flush();
                    }
                    if is_final {
                        final_waiting_conn.fetch_sub(1, Ordering::AcqRel);
                    }
                }
            });
        }
    });
    Some(guard)
}

fn decision_to_rpc_response(
    result: Result<(VoiceRepairDecision, u64, u64), RewriteError>,
    on_err: VoiceRepairRpcResponse,
) -> VoiceRepairRpcResponse {
    match result {
        Ok((VoiceRepairDecision::Edit(text), ttft_ms, total_ms)) => VoiceRepairRpcResponse {
            supported: true,
            repaired: Some(text),
            replace_prev: false,
            cancel: false,
            is_command: None,
            ttft_ms,
            total_ms,
        },
        Ok((VoiceRepairDecision::ReplacePrev(text), ttft_ms, total_ms)) => VoiceRepairRpcResponse {
            supported: true,
            repaired: Some(text),
            replace_prev: true,
            cancel: false,
            is_command: None,
            ttft_ms,
            total_ms,
        },
        Ok((VoiceRepairDecision::Cancel, ttft_ms, total_ms)) => VoiceRepairRpcResponse {
            supported: true,
            repaired: None,
            replace_prev: false,
            cancel: true,
            is_command: None,
            ttft_ms,
            total_ms,
        },
        Ok((VoiceRepairDecision::Keep, ttft_ms, total_ms)) => VoiceRepairRpcResponse {
            supported: true,
            repaired: None,
            replace_prev: false,
            cancel: false,
            is_command: None,
            ttft_ms,
            total_ms,
        },
        Err(_) => on_err,
    }
}

fn handle_socket_repair_gate(
    loaded_model: Option<&(PathBuf, Qwen3RewriteModel)>,
    req: &VoiceRepairRpcRequest,
) -> VoiceRepairRpcResponse {
    let unsupported = VoiceRepairRpcResponse {
        supported: false,
        repaired: None,
        replace_prev: false,
        cancel: false,
        is_command: None,
        ttft_ms: 0,
        total_ms: 0,
    };
    let Some((_, model)) = loaded_model else {
        return unsupported;
    };
    if req.unified_polish {
        if !model.supports_unified_polish() {
            return unsupported;
        }
        return decision_to_rpc_response(
            model.run_voice_unified_polish_speculative_with_history(
                &req.draft,
                &req.rag_hits,
                req.prev_commit.as_deref(),
                req.history.as_deref(),
            ),
            unsupported,
        );
    }
    if !model.supports_self_repair_gate() {
        return unsupported;
    }
    if let Some(sel) = req
        .selected_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return match model.run_selection_intent_gate(sel, &req.draft) {
            Ok((crate::intent::SelectionIntent::Rewrite { .. }, latency_ms)) => {
                VoiceRepairRpcResponse {
                    supported: true,
                    repaired: None,
                    replace_prev: false,
                    cancel: false,
                    is_command: Some(true),
                    ttft_ms: latency_ms,
                    total_ms: latency_ms,
                }
            }
            Ok((crate::intent::SelectionIntent::DirectReplace, latency_ms)) => {
                VoiceRepairRpcResponse {
                    supported: true,
                    repaired: None,
                    replace_prev: false,
                    cancel: false,
                    is_command: Some(false),
                    ttft_ms: latency_ms,
                    total_ms: latency_ms,
                }
            }
            Err(_) => unsupported,
        };
    }
    decision_to_rpc_response(
        model.run_voice_self_repair_gate(&req.draft, req.prev_commit.as_deref(), &req.rag_hits),
        VoiceRepairRpcResponse {
            supported: true,
            ..unsupported
        },
    )
}

fn handle_load_command<W: Write>(
    writer: &mut W,
    loaded_model: &mut Option<(PathBuf, Qwen3RewriteModel)>,
    model_dir: String,
) -> io::Result<()> {
    let target_path = PathBuf::from(&model_dir);
    let already_loaded = loaded_model
        .as_ref()
        .is_some_and(|(loaded_path, _)| loaded_path == &target_path);
    if already_loaded {
        return emit_event(writer, &OutboundRewriteEvent::Ready { model_dir });
    }
    match Qwen3RewriteModel::load(Path::new(&model_dir)) {
        Ok(model) => {
            *loaded_model = Some((target_path, model));
            emit_event(writer, &OutboundRewriteEvent::Ready { model_dir })?;
            if let Some((_, m)) = loaded_model.as_ref() {
                m.warmup_voice_polish_prefix();
            }
            Ok(())
        }
        Err(e) => emit_event(
            writer,
            &OutboundRewriteEvent::Error {
                request_id: 0,
                message: e.to_string(),
            },
        ),
    }
}

fn handle_rewrite_command<W: Write>(
    writer: &mut W,
    loaded_model: Option<&(PathBuf, Qwen3RewriteModel)>,
    signals: &WorkerSignals,
    request_id: u64,
    selected_text: &str,
    instruction: &str,
    follow_up_history: &[FollowUpTurn],
) -> io::Result<()> {
    let Some((_, model)) = loaded_model else {
        return emit_event(
            writer,
            &OutboundRewriteEvent::Error {
                request_id,
                message: "rewrite model not loaded".into(),
            },
        );
    };

    if signals.cancelled_req_id.load(Ordering::Acquire) == request_id {
        return emit_event(writer, &OutboundRewriteEvent::Cancelled { request_id });
    }

    let start_gen = signals.cancel_gen.load(Ordering::Acquire);
    let mut streamed_tokens = 0usize;
    let mut write_err: Option<io::Error> = None;

    let result = model.generate_stream(
        selected_text,
        instruction,
        follow_up_history,
        &SamplingConfig::default(),
        |delta| {
            if signals.shutdown_flag.load(Ordering::Acquire)
                || signals.cancel_gen.load(Ordering::Acquire) != start_gen
                || signals.cancelled_req_id.load(Ordering::Acquire) == request_id
            {
                return false;
            }
            streamed_tokens += 1;
            if !delta.is_empty()
                && let Err(e) = emit_event(
                    writer,
                    &OutboundRewriteEvent::Delta {
                        request_id,
                        text: delta.to_owned(),
                        tokens_generated: streamed_tokens,
                    },
                )
            {
                write_err = Some(e);
                return false;
            }
            true
        },
    );

    if let Some(err) = write_err {
        return Err(err);
    }

    let ev = match result {
        Ok(done) => OutboundRewriteEvent::Done {
            request_id,
            final_text: done.final_text,
            tokens_generated: done.tokens_generated,
            ttft_ms: done.ttft_ms,
            total_ms: done.total_ms,
        },
        Err(RewriteError::Cancelled) => OutboundRewriteEvent::Cancelled { request_id },
        Err(e) => OutboundRewriteEvent::Error {
            request_id,
            message: e.to_string(),
        },
    };
    emit_event(writer, &ev)
}

#[cfg(test)]
fn run_worker_loop<R, W>(reader: R, writer: W, idle_timeout: Option<Duration>) -> i32
where
    R: io::Read + Send + 'static,
    W: Write,
{
    run_worker_loop_with_socket(reader, writer, idle_timeout, None)
}

fn run_worker_loop_with_socket<R, W>(
    reader: R,
    mut writer: W,
    mut idle_timeout: Option<Duration>,
    socket_path: Option<PathBuf>,
) -> i32
where
    R: io::Read + Send + 'static,
    W: Write,
{
    let signals = WorkerSignals {
        cancel_gen: Arc::new(AtomicU64::new(0)),
        cancelled_req_id: Arc::new(AtomicU64::new(0)),
        shutdown_flag: Arc::new(AtomicBool::new(false)),
    };
    let (tx, rx) = spawn_stdin_reader(reader, &signals);
    let final_waiting = Arc::new(AtomicU64::new(0));
    let _sock_guard = socket_path.and_then(|p| {
        spawn_repair_socket_listener(
            p,
            tx.clone(),
            Arc::clone(&signals.shutdown_flag),
            Arc::clone(&final_waiting),
        )
    });
    let mut loaded_model: Option<(PathBuf, Qwen3RewriteModel)> = None;

    loop {
        if signals.shutdown_flag.load(Ordering::Acquire) {
            break;
        }
        let item = if let Some(timeout) = idle_timeout {
            match rx.recv_timeout(timeout) {
                Ok(msg) => msg,
                Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(msg) => msg,
                Err(mpsc::RecvError) => break,
            }
        };

        let step = match item {
            WorkerInput::Eof | WorkerInput::Command(InboundRewriteCommand::Shutdown) => break,
            WorkerInput::Command(InboundRewriteCommand::SetIdleTimeout { idle_timeout_secs }) => {
                idle_timeout =
                    (idle_timeout_secs > 0).then(|| Duration::from_secs(idle_timeout_secs));
                Ok(())
            }
            WorkerInput::SocketRepairGate { req, reply_tx } => {
                // Preempt queued low-priority background pre-polish requests immediately when a
                // final utterance request is already waiting (`clade:RFC-64` M4.1).
                if req.is_prepolish && final_waiting.load(Ordering::Acquire) > 0 {
                    let _ = reply_tx.send(VoiceRepairRpcResponse {
                        supported: true,
                        repaired: None,
                        replace_prev: false,
                        cancel: false,
                        is_command: None,
                        ttft_ms: 0,
                        total_ms: 0,
                    });
                    Ok(())
                } else {
                    let resp = handle_socket_repair_gate(loaded_model.as_ref(), &req);
                    let _ = reply_tx.send(resp);
                    Ok(())
                }
            }
            WorkerInput::ParseError(message) => emit_event(
                &mut writer,
                &OutboundRewriteEvent::Error {
                    request_id: 0,
                    message,
                },
            ),
            WorkerInput::Command(InboundRewriteCommand::Cancel { .. }) => Ok(()),
            WorkerInput::Command(InboundRewriteCommand::Load { model_dir }) => {
                handle_load_command(&mut writer, &mut loaded_model, model_dir)
            }
            WorkerInput::Command(InboundRewriteCommand::Rewrite {
                request_id,
                selected_text,
                instruction,
                follow_up_history,
            }) => handle_rewrite_command(
                &mut writer,
                loaded_model.as_ref(),
                &signals,
                request_id,
                &selected_text,
                &instruction,
                &follow_up_history,
            ),
        };
        if step.is_err() {
            return 1;
        }
    }

    drop(loaded_model);
    0
}

fn emit_event<W: Write>(writer: &mut W, event: &OutboundRewriteEvent) -> io::Result<()> {
    serde_json::to_writer(&mut *writer, event).map_err(io::Error::other)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn inbound_and_outbound_ndjson_round_trip() {
        let load = InboundRewriteCommand::Load {
            model_dir: "/tmp/qwen3".into(),
        };
        let load_json = serde_json::to_string(&load).unwrap_or_default();
        assert!(load_json.contains("\"type\":\"load\""));
        let parsed: Result<InboundRewriteCommand, _> = serde_json::from_str(&load_json);
        assert_eq!(parsed.ok(), Some(load));

        let rewrite = InboundRewriteCommand::Rewrite {
            request_id: 42,
            selected_text: "hello".into(),
            instruction: "translate to Chinese".into(),
            follow_up_history: vec![FollowUpTurn {
                instruction: "polish".into(),
                response: "Hello!".into(),
            }],
        };
        let rewrite_json = serde_json::to_string(&rewrite).unwrap_or_default();
        assert!(rewrite_json.contains("\"type\":\"rewrite\""));
        assert_eq!(
            serde_json::from_str::<InboundRewriteCommand>(&rewrite_json).ok(),
            Some(rewrite)
        );

        let set_idle = InboundRewriteCommand::SetIdleTimeout {
            idle_timeout_secs: 300,
        };
        let set_idle_json = serde_json::to_string(&set_idle).unwrap_or_default();
        assert!(set_idle_json.contains("\"type\":\"set_idle_timeout\""));
        assert_eq!(
            serde_json::from_str::<InboundRewriteCommand>(&set_idle_json).ok(),
            Some(set_idle)
        );

        let done = OutboundRewriteEvent::Done {
            request_id: 42,
            final_text: "你好".into(),
            tokens_generated: 3,
            ttft_ms: 18,
            total_ms: 45,
        };
        let done_json = serde_json::to_string(&done).unwrap_or_default();
        assert!(done_json.contains("\"type\":\"done\""));
        assert_eq!(
            serde_json::from_str::<OutboundRewriteEvent>(&done_json).ok(),
            Some(done)
        );
    }

    #[test]
    fn worker_loop_reports_error_when_rewriting_before_load_and_exits_on_shutdown() {
        let input = concat!(
            "{\"type\":\"rewrite\",\"request_id\":7,\"selected_text\":\"a\",\"instruction\":\"b\"\
             }\n",
            "{\"type\":\"shutdown\"}\n"
        );
        let mut output = Vec::new();
        let code = run_worker_loop(
            Cursor::new(input.as_bytes().to_vec()),
            &mut output,
            Some(Duration::from_secs(5)),
        );
        assert_eq!(code, 0);
        let out_str = String::from_utf8(output).unwrap_or_default();
        let line = out_str.lines().next().unwrap_or_default();
        let ev: Result<OutboundRewriteEvent, _> = serde_json::from_str(line);
        assert!(matches!(
            ev,
            Ok(OutboundRewriteEvent::Error { request_id: 7, .. })
        ));
    }

    #[test]
    fn worker_loop_exits_cleanly_on_idle_timeout() {
        // Keep the pipe open with a custom blocking reader that never sends EOF until dropped.
        struct NeverEndingReader;
        impl io::Read for NeverEndingReader {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                thread::sleep(Duration::from_secs(5));
                Ok(0)
            }
        }
        let mut output = Vec::new();
        let code = run_worker_loop(
            NeverEndingReader,
            &mut output,
            Some(Duration::from_millis(60)),
        );
        assert_eq!(code, 0);
        assert_eq!(output, [] as [u8; 0]);
    }

    #[test]
    fn worker_loop_stays_resident_when_idle_timeout_is_none_until_shutdown() {
        let input =
            "{\"type\":\"set_idle_timeout\",\"idle_timeout_secs\":0}\n{\"type\":\"shutdown\"}\n";
        let mut output = Vec::new();
        let code = run_worker_loop(Cursor::new(input.as_bytes().to_vec()), &mut output, None);
        assert_eq!(code, 0);
        assert_eq!(output, [] as [u8; 0]);
    }

    #[test]
    fn shared_unix_socket_serves_voice_repair_rpc_without_duplicating_model() {
        struct WaitReader;
        impl io::Read for WaitReader {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                thread::sleep(Duration::from_millis(450));
                Ok(0)
            }
        }

        let Ok(dir) = tempfile::tempdir() else {
            return;
        };
        let sock_path = dir.path().join("rewrite-worker.sock");
        let sock_for_worker = sock_path.clone();

        let handle = thread::spawn(move || {
            let mut out = Vec::new();
            run_worker_loop_with_socket(
                WaitReader,
                &mut out,
                Some(Duration::from_secs(2)),
                Some(sock_for_worker),
            )
        });

        // Wait briefly for listener bind then perform one RPC call.
        let mut got = None;
        for _ in 0..25 {
            if let Some(resp) =
                try_remote_voice_repair_gate_at(&sock_path, "meet at 3, no 4", None, &[])
            {
                got = Some(resp);
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            got,
            Some(VoiceRepairRpcResponse {
                supported: false,
                repaired: None,
                replace_prev: false,
                cancel: false,
                is_command: None,
                ttft_ms: 0,
                total_ms: 0,
            })
        );
        // Also exercise the selection-intent RPC request/response serialization round-trip.
        let sel_resp = try_remote_selection_intent_gate_at(&sock_path, "hello", "translate to zh");
        assert!(sel_resp.is_some());
        assert_eq!(handle.join().ok(), Some(0));
        assert!(
            !sock_path.exists(),
            "SocketCleanupGuard must unlink socket on worker exit"
        );
    }
}
