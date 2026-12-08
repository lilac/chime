//! Host-side manager for the warm-resident `Chime --voice-worker` subprocess and per-hold
//! dictation sessions.
//!
//! All audio intake from `AVAudioEngine` is non-blocking (bounded channel); worker IPC and process
//! reaping happen strictly on a dedicated background thread so the IMK main thread and realtime
//! audio callback never block on I/O.

use std::{
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::Duration,
};

use flume::{Receiver, Selector, Sender};
use serde::Serialize;

use crate::{
    VoiceError, VoiceOutputStyle,
    mel::{SAMPLE_RATE, compute_level},
    protocol::{
        HostMsg, VoiceDebugTrace, WorkerMsg, read_worker_msg, write_json_frame, write_pcm_frame,
    },
};

/// Lifecycle state of a dictation session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceState {
    /// No active dictation.
    Idle,
    /// Microphone audio is being streamed to `--voice-worker`.
    Recording,
    /// Hotkey released; waiting for final punctuated transcript.
    Finishing,
    /// Final transcript ready to commit.
    Done,
    /// Session cancelled by `Esc`, focus loss, or secure input.
    Cancelled,
}

/// UI-facing snapshot serialized across FFI to Swift.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct VoiceSnapshot {
    /// Current lifecycle phase.
    pub state: VoiceState,
    /// Latest live preview or final text.
    pub text: String,
    /// Normalized microphone loudness (`0.0..=1.0`).
    pub level: f32,
    /// Elapsed recorded duration in milliseconds.
    pub elapsed_ms: u64,
    /// Whether the worker is actively decoding.
    pub busy: bool,
    /// True while `--voice-worker` is cold-loading weights into unified memory (startup or after
    /// idle unload / model switch); cleared immediately on `WorkerMsg::Ready`.
    pub loading_model: bool,
    /// Most recent error message, if any.
    pub error: Option<String>,
    /// True if `max_record_secs` automatically ended capture.
    pub limit_reached: bool,
    /// Finalized rolling segments ready for immediate permanent commit (drained once per poll).
    pub commit_chunks: Vec<String>,
    /// True when the model indicates `text` replaces the immediately preceding voice utterance in
    /// place (including pure-voice deletion when `text` is empty).
    pub replace_prev: bool,
    /// True when the model indicates the utterance was aborted (`[NOOP]`): insert nothing and
    /// leave the preceding committed text intact.
    pub noop: bool,
    /// True when the active voice model natively supports `mode: written` or `mode: deliver`
    /// prosodic rewriting (so host-side heuristic filler rules are bypassed).
    pub native_written: bool,
    /// Structured per-utterance flight-recorder telemetry populated on `Done`.
    pub debug: Option<VoiceDebugTrace>,
}

impl Default for VoiceSnapshot {
    fn default() -> Self {
        Self {
            state: VoiceState::Idle,
            text: String::new(),
            level: 0.0,
            elapsed_ms: 0,
            busy: false,
            loading_model: false,
            error: None,
            limit_reached: false,
            commit_chunks: Vec::new(),
            replace_prev: false,
            noop: false,
            native_written: false,
            debug: None,
        }
    }
}

/// Parameters for starting a single hold-to-talk dictation session.
#[derive(Debug, Clone)]
pub struct StartSessionRequest {
    /// Path to `Chime.app/Contents/MacOS/Chime` (invoked with `--voice-worker`).
    pub executable_path: PathBuf,
    /// Directory containing the verified offline MLX voice pack.
    pub model_dir: PathBuf,
    /// Optional read-only context / personal entity bias prompt.
    pub system_prompt: String,
    /// Optional immediately preceding voice commit eligible for pure-voice `[REPLACE]` repair.
    pub prev_commit: String,
    /// Enable streaming live preview while speaking.
    pub live_preview: bool,
    /// Maximum utterance duration in seconds.
    pub max_record_secs: u64,
    /// Post-processing style (`raw`, `light_clean`, `written_polish`).
    pub output_style: VoiceOutputStyle,
}

enum ControlCmd {
    Start {
        req: StartSessionRequest,
        session_id: u64,
    },
    Flush {
        session_id: u64,
    },
    Cancel {
        session_id: u64,
    },
    SetIdleTimeout {
        idle_timeout_secs: u64,
    },
    ShutdownWorker,
}

struct PcmCmd {
    session_id: u64,
    samples: Vec<f32>,
}

#[derive(Debug)]
struct SharedState {
    session_id: u64,
    snapshot: VoiceSnapshot,
    samples_accepted: usize,
    sample_limit: usize,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Thread-safe coordinator managing one warm `--voice-worker` subprocess and active dictation
/// state.
#[derive(Debug)]
pub struct VoiceCoordinator {
    /// Unbounded control channel (`Start`, `Flush`, `Cancel`, `ShutdownWorker`) so control signals
    /// are never dropped under realtime PCM backpressure.
    ctrl_tx: Sender<ControlCmd>,
    /// Bounded lossy realtime PCM channel fed from `AVAudioEngine`'s audio tap.
    pcm_tx: Sender<PcmCmd>,
    shared: Arc<Mutex<SharedState>>,
    /// Configured idle exit timeout in seconds (`0` = stay resident forever).
    idle_timeout_secs: Arc<AtomicU64>,
    /// True when `--voice-worker` is currently alive with its model loaded in unified memory.
    worker_warm: Arc<AtomicBool>,
}

impl Default for VoiceCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceCoordinator {
    /// Spawns the lightweight host I/O supervisor thread (does NOT spawn `--voice-worker` until
    /// the user actually begins a dictation).
    #[must_use]
    pub fn new() -> Self {
        let (ctrl_tx, ctrl_rx) = flume::unbounded::<ControlCmd>();
        let (pcm_tx, pcm_rx) = flume::bounded::<PcmCmd>(256);
        let shared = Arc::new(Mutex::new(SharedState {
            session_id: 0,
            snapshot: VoiceSnapshot::default(),
            samples_accepted: 0,
            sample_limit: SAMPLE_RATE * 600,
        }));
        let idle_timeout_secs = Arc::new(AtomicU64::new(0));
        let worker_warm = Arc::new(AtomicBool::new(false));
        let bg_shared = Arc::clone(&shared);
        let bg_idle_timeout = Arc::clone(&idle_timeout_secs);
        let bg_worker_warm = Arc::clone(&worker_warm);
        let _ = thread::Builder::new()
            .name("chime-voice-host".into())
            .spawn(move || {
                supervisor_loop(
                    &ctrl_rx,
                    &pcm_rx,
                    &bg_shared,
                    &bg_idle_timeout,
                    &bg_worker_warm,
                );
            });
        Self {
            ctrl_tx,
            pcm_tx,
            shared,
            idle_timeout_secs,
            worker_warm,
        }
    }

    /// Starts a new hold-to-talk dictation session (cancelling any prior unfinished session).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::InvalidPack`] if required model files are missing on disk.
    pub fn start_session(&self, req: StartSessionRequest) -> Result<(), VoiceError> {
        for required in [
            "model.safetensors",
            "voice_config.json",
            "vocab.json",
            "merges.txt",
        ] {
            if !req.model_dir.join(required).is_file() {
                return Err(VoiceError::InvalidPack(format!(
                    "本地语音模型缺少 {required}，请在「偏好设置 → 语音输入」重新下载"
                )));
            }
        }
        if !req.executable_path.is_file() {
            return Err(VoiceError::InvalidPack(format!(
                "找不到语音推理程序：{}",
                req.executable_path.display()
            )));
        }

        let max_secs = req.max_record_secs.clamp(10, 1800);
        let cold_start = !self.worker_warm.load(Ordering::Acquire);
        let sid = {
            let mut g = lock(&self.shared);
            g.session_id = g.session_id.wrapping_add(1).max(1);
            g.samples_accepted = 0;
            g.sample_limit = usize::try_from(max_secs).unwrap_or(600) * SAMPLE_RATE;
            g.snapshot = VoiceSnapshot {
                state: VoiceState::Recording,
                text: String::new(),
                level: 0.0,
                elapsed_ms: 0,
                busy: true,
                loading_model: cold_start,
                error: None,
                limit_reached: false,
                commit_chunks: Vec::new(),
                replace_prev: false,
                noop: false,
                native_written: false,
                debug: None,
            };
            g.session_id
        };

        let _ = self.ctrl_tx.send(ControlCmd::Start {
            req,
            session_id: sid,
        });
        Ok(())
    }

    /// Non-blocking PCM intake called from `AVAudioEngine`'s realtime tap thread.
    pub fn push_pcm(&self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let (sid, take, hit_limit) = {
            let mut g = lock(&self.shared);
            if g.snapshot.state != VoiceState::Recording {
                return;
            }
            let room = g.sample_limit.saturating_sub(g.samples_accepted);
            let take = room.min(samples.len());
            g.samples_accepted += take;
            g.snapshot.level = compute_level(&samples[..take]);
            g.snapshot.elapsed_ms =
                (g.samples_accepted as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
            let hit_limit = g.samples_accepted >= g.sample_limit;
            if hit_limit {
                g.snapshot.limit_reached = true;
                g.snapshot.state = VoiceState::Finishing;
                g.snapshot.busy = true;
                g.snapshot.level = 0.0;
            }
            (g.session_id, take, hit_limit)
        };

        if take > 0 {
            let _ = self.pcm_tx.try_send(PcmCmd {
                session_id: sid,
                samples: samples[..take].to_vec(),
            });
        }
        if hit_limit {
            let _ = self.ctrl_tx.send(ControlCmd::Flush { session_id: sid });
        }
    }

    /// Stops recording and requests the final punctuated transcript.
    pub fn stop(&self) {
        let sid = {
            let mut g = lock(&self.shared);
            if g.snapshot.state != VoiceState::Recording {
                return;
            }
            g.snapshot.state = VoiceState::Finishing;
            g.snapshot.busy = true;
            g.snapshot.level = 0.0;
            g.session_id
        };
        let _ = self.ctrl_tx.send(ControlCmd::Flush { session_id: sid });
    }

    /// Cancels the active dictation and discards uncommitted text.
    pub fn cancel(&self) {
        let sid = {
            let mut g = lock(&self.shared);
            if matches!(g.snapshot.state, VoiceState::Idle | VoiceState::Cancelled) {
                return;
            }
            g.snapshot.state = VoiceState::Cancelled;
            g.snapshot.text.clear();
            g.snapshot.busy = false;
            g.snapshot.loading_model = false;
            g.snapshot.level = 0.0;
            g.session_id
        };
        let _ = self.ctrl_tx.send(ControlCmd::Cancel { session_id: sid });
    }

    /// Resets session snapshot back to `Idle` after commit without killing the warm worker.
    pub fn end(&self) {
        let mut g = lock(&self.shared);
        g.snapshot = VoiceSnapshot::default();
    }

    /// Updates the idle auto-exit timeout (`0` = stay resident forever; `> 0` = exit cleanly after
    /// that many seconds of inactivity) and hot-updates any live `--voice-worker`.
    pub fn set_idle_timeout_secs(&self, idle_timeout_secs: u64) {
        self.idle_timeout_secs
            .store(idle_timeout_secs, Ordering::Release);
        let _ = self
            .ctrl_tx
            .send(ControlCmd::SetIdleTimeout { idle_timeout_secs });
    }

    /// Terminates the warm `--voice-worker` subprocess immediately (called when the user disables
    /// voice input, clicks manual memory release, or deletes the local model pack so 100% of
    /// unified memory is reclaimed).
    pub fn shutdown_worker(&self) {
        self.worker_warm.store(false, Ordering::Release);
        self.cancel();
        let _ = self.ctrl_tx.send(ControlCmd::ShutdownWorker);
    }

    /// Returns the latest UI snapshot without draining pending `commit_chunks`.
    #[must_use]
    pub fn snapshot(&self) -> VoiceSnapshot {
        lock(&self.shared).snapshot.clone()
    }

    /// Returns the latest UI snapshot and atomically drains any newly finalized rolling
    /// `commit_chunks` so each committed paragraph is inserted into the host app exactly once.
    #[must_use]
    pub fn take_snapshot(&self) -> VoiceSnapshot {
        let mut g = lock(&self.shared);
        let mut snap = g.snapshot.clone();
        snap.commit_chunks = std::mem::take(&mut g.snapshot.commit_chunks);
        snap
    }
}

impl Drop for VoiceCoordinator {
    fn drop(&mut self) {
        let _ = self.ctrl_tx.send(ControlCmd::ShutdownWorker);
    }
}

struct LiveWorker {
    child: Child,
    stdin: ChildStdin,
    dead: Arc<AtomicBool>,
}

impl LiveWorker {
    fn spawn(
        executable: &PathBuf,
        idle_timeout_secs: u64,
        shared: Arc<Mutex<SharedState>>,
        worker_warm: Arc<AtomicBool>,
    ) -> Result<Self, VoiceError> {
        let mut child = Command::new(executable)
            .args([
                "--voice-worker",
                "--idle-timeout",
                &idle_timeout_secs.to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| VoiceError::Protocol("missing worker stdin".into()))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| VoiceError::Protocol("missing worker stdout".into()))?;

        let dead = Arc::new(AtomicBool::new(false));
        let dead_flag = Arc::clone(&dead);
        // Apply worker replies directly into `SharedState` as soon as the JSON frame arrives on
        // stdout (0 ms latency instead of waiting on `supervisor_loop`'s 25 ms `recv_timeout`).
        let _ = thread::Builder::new()
            .name("chime-voice-stdout".into())
            .spawn(move || {
                loop {
                    if let Ok(Some(msg)) = read_worker_msg(&mut stdout) {
                        apply_worker_msg(msg, &shared, &worker_warm);
                    } else {
                        dead_flag.store(true, Ordering::Release);
                        worker_warm.store(false, Ordering::Release);
                        let mut g = lock(&shared);
                        if matches!(
                            g.snapshot.state,
                            VoiceState::Recording | VoiceState::Finishing
                        ) {
                            g.snapshot.error = Some("语音推理进程已退出，请重试".into());
                            g.snapshot.state = VoiceState::Done;
                            g.snapshot.busy = false;
                            g.snapshot.loading_model = false;
                            g.snapshot.level = 0.0;
                        }
                        break;
                    }
                }
            });

        Ok(Self { child, stdin, dead })
    }

    fn is_alive(&mut self) -> bool {
        !self.dead.load(Ordering::Acquire) && matches!(self.child.try_wait(), Ok(None))
    }

    fn shutdown(mut self) {
        let _ = write_json_frame(&mut self.stdin, &HostMsg::Shutdown);
        drop(self.stdin);
        for _ in 0..10 {
            if !matches!(self.child.try_wait(), Ok(None)) {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn apply_worker_msg(msg: WorkerMsg, shared: &Mutex<SharedState>, worker_warm: &AtomicBool) {
    let msg_sid = msg.session_id();
    let mut g = lock(shared);
    if msg_sid != 0 && msg_sid != g.session_id {
        // Stale reply from an earlier cancelled/superseded dictation session: ignore cleanly.
        return;
    }
    match msg {
        WorkerMsg::Loading { .. } => {
            if matches!(
                g.snapshot.state,
                VoiceState::Recording | VoiceState::Finishing
            ) {
                g.snapshot.loading_model = true;
            }
        }
        WorkerMsg::Ready { native_written, .. } => {
            worker_warm.store(true, Ordering::Release);
            if matches!(
                g.snapshot.state,
                VoiceState::Recording | VoiceState::Finishing
            ) {
                g.snapshot.loading_model = false;
                g.snapshot.native_written = native_written;
                if g.snapshot.state == VoiceState::Recording {
                    g.snapshot.busy = false;
                }
            }
        }
        WorkerMsg::Partial {
            text, replace_prev, ..
        } => {
            if g.snapshot.state == VoiceState::Recording {
                g.snapshot.text = text;
                g.snapshot.replace_prev = replace_prev;
            }
        }
        WorkerMsg::CommitSegment { text, .. } => {
            if matches!(
                g.snapshot.state,
                VoiceState::Recording | VoiceState::Finishing
            ) {
                if !text.is_empty() {
                    g.snapshot.commit_chunks.push(text);
                }
                g.snapshot.text.clear();
                g.snapshot.replace_prev = false;
            }
        }
        WorkerMsg::Final {
            text,
            replace_prev,
            noop,
            debug,
            ..
        } => {
            if matches!(
                g.snapshot.state,
                VoiceState::Recording | VoiceState::Finishing
            ) {
                g.snapshot.text = text;
                g.snapshot.replace_prev = replace_prev;
                g.snapshot.noop = noop;
                g.snapshot.debug = debug;
                g.snapshot.state = VoiceState::Done;
                g.snapshot.busy = false;
                g.snapshot.loading_model = false;
                g.snapshot.level = 0.0;
            }
        }
        WorkerMsg::Error { message, .. } => {
            if matches!(
                g.snapshot.state,
                VoiceState::Recording | VoiceState::Finishing
            ) {
                g.snapshot.error = Some(message);
                g.snapshot.state = VoiceState::Done;
                g.snapshot.busy = false;
                g.snapshot.loading_model = false;
                g.snapshot.level = 0.0;
            }
        }
    }
}

fn mark_session_done(shared: &Mutex<SharedState>, session_id: u64, error: Option<String>) {
    let mut g = lock(shared);
    if g.session_id == session_id {
        if let Some(err) = error {
            g.snapshot.error = Some(err);
        }
        g.snapshot.state = VoiceState::Done;
        g.snapshot.busy = false;
        g.snapshot.loading_model = false;
        g.snapshot.level = 0.0;
    }
}

fn teardown_worker(worker: &mut Option<LiveWorker>, worker_warm: &AtomicBool) {
    worker_warm.store(false, Ordering::Release);
    if let Some(dead) = worker.take() {
        dead.shutdown();
    }
}

enum SupervisorEvent {
    Ctrl(ControlCmd),
    Pcm(PcmCmd),
    Disconnected,
}

fn next_supervisor_event(
    ctrl_rx: &Receiver<ControlCmd>,
    pcm_rx: &Receiver<PcmCmd>,
) -> Option<SupervisorEvent> {
    if let Ok(c) = ctrl_rx.try_recv() {
        return Some(SupervisorEvent::Ctrl(c));
    }
    Selector::new()
        .recv(ctrl_rx, |r| {
            r.map_or(SupervisorEvent::Disconnected, SupervisorEvent::Ctrl)
        })
        .recv(pcm_rx, |r| {
            r.map_or(SupervisorEvent::Disconnected, SupervisorEvent::Pcm)
        })
        .wait_timeout(Duration::from_millis(250))
        .ok()
}

fn handle_start_cmd(
    worker: &mut Option<LiveWorker>,
    shared: &Arc<Mutex<SharedState>>,
    idle_timeout_secs: u64,
    worker_warm: &Arc<AtomicBool>,
    req: StartSessionRequest,
    session_id: u64,
) {
    let alive = worker.as_mut().is_some_and(LiveWorker::is_alive);
    if !alive {
        teardown_worker(worker, worker_warm);
        {
            let mut g = lock(shared);
            if g.session_id == session_id
                && matches!(
                    g.snapshot.state,
                    VoiceState::Recording | VoiceState::Finishing
                )
            {
                g.snapshot.loading_model = true;
            }
        }
        match LiveWorker::spawn(
            &req.executable_path,
            idle_timeout_secs,
            Arc::clone(shared),
            Arc::clone(worker_warm),
        ) {
            Ok(w) => *worker = Some(w),
            Err(e) => {
                mark_session_done(shared, session_id, Some(format!("无法启动语音子进程：{e}")));
                return;
            }
        }
    }
    if let Some(w) = worker.as_mut() {
        let init_msg = HostMsg::Init {
            session_id,
            model_dir: req.model_dir.to_string_lossy().into_owned(),
            system_prompt: req.system_prompt,
            live_preview: req.live_preview,
            max_record_secs: req.max_record_secs,
            output_style: req.output_style,
            prev_commit: req.prev_commit,
        };
        if let Err(e) = write_json_frame(&mut w.stdin, &init_msg) {
            mark_session_done(shared, session_id, Some(format!("发送语音初始化失败：{e}")));
            teardown_worker(worker, worker_warm);
        }
    }
}

fn supervisor_loop(
    ctrl_rx: &Receiver<ControlCmd>,
    pcm_rx: &Receiver<PcmCmd>,
    shared: &Arc<Mutex<SharedState>>,
    idle_timeout_secs: &Arc<AtomicU64>,
    worker_warm: &Arc<AtomicBool>,
) {
    let mut worker: Option<LiveWorker> = None;
    let mut active_sid: u64 = 0;

    loop {
        if worker
            .as_ref()
            .is_some_and(|w| w.dead.load(Ordering::Acquire))
        {
            teardown_worker(&mut worker, worker_warm);
        }

        let Some(event) = next_supervisor_event(ctrl_rx, pcm_rx) else {
            // Reap worker cleanly if it exited on its own after the configured idle timeout.
            if worker.as_mut().is_some_and(|w| !w.is_alive()) {
                teardown_worker(&mut worker, worker_warm);
            }
            continue;
        };

        match event {
            SupervisorEvent::Disconnected => break,
            SupervisorEvent::Ctrl(ControlCmd::ShutdownWorker) => {
                teardown_worker(&mut worker, worker_warm);
                active_sid = 0;
            }
            SupervisorEvent::Ctrl(ControlCmd::SetIdleTimeout {
                idle_timeout_secs: secs,
            }) => {
                if let Some(w) = worker.as_mut()
                    && w.is_alive()
                    && write_json_frame(
                        &mut w.stdin,
                        &HostMsg::SetIdleTimeout {
                            idle_timeout_secs: secs,
                        },
                    )
                    .is_err()
                {
                    teardown_worker(&mut worker, worker_warm);
                }
            }
            SupervisorEvent::Ctrl(ControlCmd::Start { req, session_id }) => {
                active_sid = session_id;
                let timeout = idle_timeout_secs.load(Ordering::Acquire);
                handle_start_cmd(&mut worker, shared, timeout, worker_warm, req, session_id);
            }
            SupervisorEvent::Pcm(PcmCmd {
                session_id,
                samples,
            }) => {
                if session_id != active_sid {
                    continue;
                }
                if let Some(w) = worker.as_mut()
                    && write_pcm_frame(&mut w.stdin, &samples).is_err()
                {
                    teardown_worker(&mut worker, worker_warm);
                    let mut g = lock(shared);
                    if g.session_id == session_id && g.snapshot.state == VoiceState::Recording {
                        g.snapshot.error = Some("语音音频通道中断，请重试".into());
                        g.snapshot.state = VoiceState::Done;
                        g.snapshot.busy = false;
                        g.snapshot.loading_model = false;
                        g.snapshot.level = 0.0;
                    }
                }
            }
            SupervisorEvent::Ctrl(ControlCmd::Flush { session_id }) => {
                if session_id != active_sid {
                    continue;
                }
                // Drain any remaining queued PCM for this session before sending `Flush` so the
                // tail audio spoken right before key-up is never cut off!
                while let Ok(pcm) = pcm_rx.try_recv() {
                    if pcm.session_id == session_id
                        && let Some(w) = worker.as_mut()
                        && write_pcm_frame(&mut w.stdin, &pcm.samples).is_err()
                    {
                        teardown_worker(&mut worker, worker_warm);
                        break;
                    }
                }
                if let Some(w) = worker.as_mut() {
                    if write_json_frame(&mut w.stdin, &HostMsg::Flush).is_err() {
                        teardown_worker(&mut worker, worker_warm);
                        mark_session_done(shared, session_id, None);
                    }
                } else {
                    mark_session_done(shared, session_id, None);
                }
            }
            SupervisorEvent::Ctrl(ControlCmd::Cancel { session_id }) => {
                if session_id != active_sid {
                    continue;
                }
                if let Some(w) = worker.as_mut()
                    && write_json_frame(&mut w.stdin, &HostMsg::Cancel).is_err()
                {
                    teardown_worker(&mut worker, worker_warm);
                }
            }
        }
    }

    teardown_worker(&mut worker, worker_warm);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_worker_final_cannot_corrupt_newer_session() {
        let shared = Mutex::new(SharedState {
            session_id: 2,
            snapshot: VoiceSnapshot {
                state: VoiceState::Recording,
                busy: true,
                loading_model: true,
                ..VoiceSnapshot::default()
            },
            samples_accepted: 0,
            sample_limit: SAMPLE_RATE * 60,
        });
        let worker_warm = AtomicBool::new(false);

        apply_worker_msg(
            WorkerMsg::Final {
                session_id: 1,
                text: "old session text".into(),
                replace_prev: false,
                noop: false,
                debug: None,
            },
            &shared,
            &worker_warm,
        );

        let snap = lock(&shared).snapshot.clone();
        assert_eq!(snap.state, VoiceState::Recording);
        assert_eq!(snap.text, "");
        assert!(snap.loading_model);
        assert!(!worker_warm.load(Ordering::Acquire));

        apply_worker_msg(WorkerMsg::Loading { session_id: 2 }, &shared, &worker_warm);
        assert!(lock(&shared).snapshot.loading_model);

        apply_worker_msg(
            WorkerMsg::Ready {
                session_id: 2,
                native_written: true,
            },
            &shared,
            &worker_warm,
        );
        let snap2 = lock(&shared).snapshot.clone();
        assert!(!snap2.busy);
        assert!(!snap2.loading_model);
        assert!(snap2.native_written);
        assert!(worker_warm.load(Ordering::Acquire));
    }
}
