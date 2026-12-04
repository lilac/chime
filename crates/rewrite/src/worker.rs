//! Isolated `Chime --rewrite-worker` NDJSON stdin/stdout subprocess loop.
//!
//! Runs the local MLX Qwen3 Instruct model completely out-of-process from the IMK daemon:
//! - Background stdin reader thread immediately triggers an atomic cancel generation counter so an
//!   in-flight rewrite aborts on the very next token without stalling on IPC.
//! - Automatic **60-second idle exit** returns 100% of Metal unified memory back to macOS.

use std::{
    io::{self, BufRead, Write},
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
    backend::RewriteBackend,
    model::{Qwen3RewriteModel, SamplingConfig},
    prompt::FollowUpTurn,
};

/// Default idle residency timeout (`60` seconds) before `--rewrite-worker` exits to reclaim 100%
/// of Metal unified memory.
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 60;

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

enum WorkerInput {
    Command(InboundRewriteCommand),
    ParseError(String),
    Eof,
}

/// Entry point for the isolated `Chime --rewrite-worker` subprocess.
///
/// Reads NDJSON [`InboundRewriteCommand`] lines from `stdin`, streams [`OutboundRewriteEvent`]
/// lines to `stdout`, and automatically exits with code `0` after [`DEFAULT_IDLE_EXIT_SECS`] (60s)
/// of inactivity so macOS reclaims 100% of Metal unified memory.
#[must_use]
pub fn run_worker_main_with<B: RewriteBackend>() -> i32 {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_worker_loop::<B, _, _>(
        stdin,
        stdout.lock(),
        Duration::from_secs(DEFAULT_IDLE_EXIT_SECS),
    )
}

struct WorkerSignals {
    cancel_gen: Arc<AtomicU64>,
    cancelled_req_id: Arc<AtomicU64>,
    shutdown_flag: Arc<AtomicBool>,
}

fn spawn_stdin_reader<R>(reader: R, signals: &WorkerSignals) -> mpsc::Receiver<WorkerInput>
where
    R: io::Read + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<WorkerInput>();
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
                    let _ = tx.send(WorkerInput::Command(InboundRewriteCommand::Cancel {
                        request_id,
                    }));
                }
                Ok(InboundRewriteCommand::Shutdown) => {
                    shutdown.store(true, Ordering::Release);
                    cancel_gen.fetch_add(1, Ordering::AcqRel);
                    let _ = tx.send(WorkerInput::Command(InboundRewriteCommand::Shutdown));
                    return;
                }
                Ok(cmd) => {
                    if matches!(cmd, InboundRewriteCommand::Rewrite { .. }) {
                        cancel_gen.fetch_add(1, Ordering::AcqRel);
                    }
                    if tx.send(WorkerInput::Command(cmd)).is_err() {
                        return;
                    }
                }
                Err(e) => {
                    let _ = tx.send(WorkerInput::ParseError(format!(
                        "invalid NDJSON command: {e}"
                    )));
                }
            }
        }
        shutdown.store(true, Ordering::Release);
        cancel_gen.fetch_add(1, Ordering::AcqRel);
        let _ = tx.send(WorkerInput::Eof);
    });
    rx
}

fn handle_load_command<B: RewriteBackend, W: Write>(
    writer: &mut W,
    loaded_model: &mut Option<(PathBuf, Qwen3RewriteModel<B>)>,
    model_dir: String,
) -> io::Result<()> {
    let target_path = PathBuf::from(&model_dir);
    let already_loaded = loaded_model
        .as_ref()
        .is_some_and(|(loaded_path, _)| loaded_path == &target_path);
    if already_loaded {
        return emit_event(writer, &OutboundRewriteEvent::Ready { model_dir });
    }
    match Qwen3RewriteModel::<B>::load(Path::new(&model_dir)) {
        Ok(model) => {
            *loaded_model = Some((target_path, model));
            emit_event(writer, &OutboundRewriteEvent::Ready { model_dir })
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

fn handle_rewrite_command<B: RewriteBackend, W: Write>(
    writer: &mut W,
    loaded_model: Option<&(PathBuf, Qwen3RewriteModel<B>)>,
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

    B::clear_cache();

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

fn run_worker_loop<B, R, W>(reader: R, mut writer: W, idle_timeout: Duration) -> i32
where
    B: RewriteBackend,
    R: io::Read + Send + 'static,
    W: Write,
{
    let signals = WorkerSignals {
        cancel_gen: Arc::new(AtomicU64::new(0)),
        cancelled_req_id: Arc::new(AtomicU64::new(0)),
        shutdown_flag: Arc::new(AtomicBool::new(false)),
    };
    let rx = spawn_stdin_reader(reader, &signals);
    let mut loaded_model: Option<(PathBuf, Qwen3RewriteModel<B>)> = None;

    loop {
        if signals.shutdown_flag.load(Ordering::Acquire) {
            break;
        }
        let item = match rx.recv_timeout(idle_timeout) {
            Ok(msg) => msg,
            Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => break,
        };

        let step = match item {
            WorkerInput::Eof | WorkerInput::Command(InboundRewriteCommand::Shutdown) => break,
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
    B::clear_cache();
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
        let code = run_worker_loop::<crate::testing::MockBackend, _, _>(
            Cursor::new(input.as_bytes().to_vec()),
            &mut output,
            Duration::from_secs(5),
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
        let code = run_worker_loop::<crate::testing::MockBackend, _, _>(
            NeverEndingReader,
            &mut output,
            Duration::from_millis(60),
        );
        assert_eq!(code, 0);
        assert_eq!(output, [] as [u8; 0]);
    }
}
