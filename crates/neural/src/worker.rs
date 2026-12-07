//! Dedicated actor thread owning the non-`Send` `mlx_rs::Array` Metal GPU reranker + `Multi-LoRA`
//! sidecar adapters, communicating strictly via `flume` channels.

use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use flume::{Receiver, Sender, TrySendError};

use crate::{
    BeamCancelToken, LoraMountSpec, ModelConfig, NeuralBeamCandidate, NeuralError,
    SafetensorsReranker, ScoringMode, Tier2Config,
};

/// Request for Route A (Pinyin-constrained autoregressive neural beam search + exact-lexicon
/// Bayesian fusion) dispatched to the dedicated Metal GPU actor thread.
#[derive(Debug, Clone)]
pub struct RouteADecodeRequest {
    /// Active `macOS` host application bundle identifier (for `Multi-LoRA` dynamic routing).
    pub app_bundle_id: String,
    /// Left context string before the cursor.
    pub left_context: String,
    /// Raw preedit keystroke buffer.
    pub raw_input: String,
    /// Active keyboard scheme (`Full` or Shuangpin).
    pub scheme: ShuangpinScheme,
    /// Active fuzzy Pinyin configuration.
    pub fuzzy: FuzzyConfig,
    /// Whether to apply Pangu spacing around English tokens.
    pub pangu_spacing: bool,
    /// Scoring mode (`ClosedSentence` vs `OpenContextual`).
    pub scoring_mode: ScoringMode,
    /// Autoregressive beam width (typically `8`).
    pub beam_width: usize,
    /// Optional full-span Stage-1 lexicon / `.imepack` / fuzzy / typo proposals `(surface,
    /// acoustic_channel_cost, is_exact)` scored strictly on the exact same Bayesian
    /// `log P_LM(Y | C) + channel_cost` scale (zero static unigram bias).
    pub extra_stage1_candidates: Vec<(String, f32, bool)>,
    /// Recently committed cross-window session entities (`2..=6` chars, RAM-only) boosted cleanly
    /// on exact-pinyin matches without polluting Transformer `left_context`.
    pub session_entities: Vec<String>,
    /// Personal/session entities `(compact_pinyin, surface, boost)` injected directly as
    /// multi-token span edges inside Route A neural beam search so rare names and project
    /// codenames survive early pruning inside long sentences.
    pub dynamic_entities: Vec<(String, String, f32)>,
}

/// Asynchronous rerank job dispatched off the synchronous keystroke hot path.
#[derive(Debug, Clone)]
pub struct RerankJob {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic keystroke generation ID.
    pub generation_id: u64,
    /// Active `macOS` host application bundle identifier (for `Multi-LoRA` dynamic routing).
    pub app_bundle_id: String,
    /// Left context string before the cursor.
    pub left_context: String,
    /// Candidate surface strings from Stage 1.
    pub candidate_texts: Vec<String>,
    /// Scoring mode (closed sentence vs mid-sentence open contextual continuation).
    pub scoring_mode: ScoringMode,
    /// Timestamp when the keystroke arrived.
    pub dispatched_at: Instant,
}

/// Completed Stage-2 rerank scores delivered back to the session coordinator.
#[derive(Debug, Clone)]
pub struct RerankResult {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic keystroke generation ID.
    pub generation_id: u64,
    /// Additive neural score deltas aligned with `candidate_texts`.
    pub bonus_scores: Vec<f32>,
    /// End-to-end elapsed time in milliseconds since `dispatched_at`.
    pub elapsed_ms: u64,
}

/// Completed asynchronous Route A neural beam decode delivered back to the session coordinator
/// whenever a keystroke's GPU beam search exceeds the frame-0 synchronous budget.
#[derive(Debug, Clone)]
pub struct RouteAResult {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic keystroke generation ID.
    pub generation_id: u64,
    /// Ranked Route A neural beam candidates.
    pub candidates: Vec<NeuralBeamCandidate>,
    /// End-to-end elapsed time in milliseconds since `dispatched_at`.
    pub elapsed_ms: u64,
    /// True when this result came from the Phase-2 Tier-2 reranker upgrade rather than Phase-1
    /// Tier-1 Route A (`RFC-64 M0.7`).
    pub is_tier2: bool,
}

/// Asynchronous post-commit neural ghost suggestion job (`SmartPunctHead` + `EagleGhostHead`),
/// strictly lowest priority so it never delays active keystroke decoding.
#[derive(Debug, Clone)]
pub struct GhostJob {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic session generation ID (drops stale ghost if user starts typing).
    pub generation_id: u64,
    /// Trailing committed context ending at cursor.
    pub left_context: String,
    /// Whether `EAGLE-1L` multi-char phrase continuation is enabled.
    pub enable_eagle: bool,
    /// Whether `SmartPunctHead` punctuation prediction is enabled.
    pub enable_smart_punct: bool,
}

/// Completed asynchronous post-commit ghost suggestion delivered back to the coordinator.
#[derive(Debug, Clone)]
pub struct GhostResult {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic session generation ID.
    pub generation_id: u64,
    /// High-confidence ghost text (`⇥ Tab` to accept).
    pub ghost_text: String,
}

enum ActorCmd {
    Async(RerankJob),
    TimedOrAsync {
        job: RerankJob,
        sync_reply_tx: Sender<Vec<f32>>,
    },
    Sync {
        left_context: String,
        app_bundle_id: String,
        candidate_texts: Vec<String>,
        scoring_mode: ScoringMode,
        deadline: Option<Instant>,
        reply_tx: Sender<Vec<f32>>,
    },
    MeanCharLogProb {
        left_context: String,
        candidate_texts: Vec<String>,
        deadline: Option<Instant>,
        reply_tx: Sender<Vec<Option<f32>>>,
    },
    RouteADecode {
        req: RouteADecodeRequest,
        reply_tx: Sender<Vec<NeuralBeamCandidate>>,
    },
    RouteATimedOrAsync {
        session_id: u64,
        generation_id: u64,
        seq: u64,
        coalesce: Duration,
        dispatched_at: Instant,
        req: RouteADecodeRequest,
        sync_reply_tx: Sender<Vec<NeuralBeamCandidate>>,
    },
    /// Wakes a pending `RouteATimedOrAsync` out of its burst-typing coalesce sleep immediately
    /// when the user commits with Space or punctuation right after typing the last letter.
    FlushRouteA,
    /// Releases transient KV/beam caches and MLX Metal cached buffers back to macOS unified memory.
    TrimMemory,
    Ghost(GhostJob),
    ConfigureTier2 {
        model_dir: Option<PathBuf>,
        config: Tier2Config,
        reply_tx: Option<Sender<Result<bool, String>>>,
    },
    SetSearchConfig {
        beam_cfg: crate::BeamSearchConfig,
        channel_cfg: crate::ChannelConfig,
    },
}

/// Push-notification wake callback invoked by the GPU worker thread immediately upon emitting
/// an asynchronous result so the host UI wakes without fixed polling latency (`clade:RFC-64` M4.2).
pub type AsyncWakeCallback = Arc<dyn Fn() + Send + Sync>;

/// Thread-safe (`Send + Sync`) handle to the dedicated MLX Metal GPU actor thread.
#[derive(Clone)]
pub struct AsyncRerankHandle {
    cmd_tx: Sender<ActorCmd>,
    result_rx: Receiver<RerankResult>,
    route_a_result_rx: Receiver<RouteAResult>,
    ghost_result_rx: Receiver<GhostResult>,
    config: ModelConfig,
    lora_count: usize,
    has_constrained_decoder: bool,
    has_neural_ghost: bool,
    tier2_active: Arc<AtomicBool>,
    worker_busy: Arc<AtomicBool>,
    route_a_seq: Arc<AtomicU64>,
    tier2_changed_top1: Arc<AtomicU64>,
    wake_cb: Arc<Mutex<Option<AsyncWakeCallback>>>,
}

impl std::fmt::Debug for AsyncRerankHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncRerankHandle")
            .field("lora_count", &self.lora_count)
            .field("has_constrained_decoder", &self.has_constrained_decoder)
            .field("has_neural_ghost", &self.has_neural_ghost)
            .finish_non_exhaustive()
    }
}

impl AsyncRerankHandle {
    /// Spawns a dedicated actor thread that loads `model_dir` onto Metal GPU and owns the
    /// `SafetensorsReranker` exclusively without locks.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading or validating the model inside the worker thread fails.
    pub fn spawn_from_dir(model_dir: &Path) -> Result<Self, NeuralError> {
        Self::spawn_from_dir_with_loras(model_dir, Vec::new())
    }

    /// Spawns a dedicated actor thread loading `model_dir` plus zero or more `Multi-LoRA` sidecar
    /// adapters onto Metal GPU.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading the base model fails.
    #[allow(clippy::too_many_lines)]
    pub fn spawn_from_dir_with_loras(
        model_dir: &Path,
        loras: Vec<LoraMountSpec>,
    ) -> Result<Self, NeuralError> {
        let dir_owned = model_dir.to_path_buf();
        let (init_tx, init_rx) =
            flume::bounded::<Result<(ModelConfig, usize, bool, bool), NeuralError>>(1);
        let (cmd_tx, cmd_rx) = flume::bounded::<ActorCmd>(16);
        let (result_tx, result_rx) = flume::bounded::<RerankResult>(16);
        let (route_a_result_tx, route_a_result_rx) = flume::bounded::<RouteAResult>(16);
        let (ghost_result_tx, ghost_result_rx) = flume::bounded::<GhostResult>(8);
        let tier2_active = Arc::new(AtomicBool::new(false));
        let tier2_flag = Arc::clone(&tier2_active);
        let worker_busy = Arc::new(AtomicBool::new(false));
        let busy_flag = Arc::clone(&worker_busy);
        let route_a_seq = Arc::new(AtomicU64::new(0));
        let worker_route_a_seq = Arc::clone(&route_a_seq);
        let tier2_changed_top1 = Arc::new(AtomicU64::new(0));
        let worker_tier2_changed = Arc::clone(&tier2_changed_top1);
        let wake_cb: Arc<Mutex<Option<AsyncWakeCallback>>> = Arc::new(Mutex::new(None));
        let worker_wake_cb = Arc::clone(&wake_cb);

        std::thread::spawn(move || {
            let mut reranker = match SafetensorsReranker::load_dir_with_loras(&dir_owned, &loras) {
                Ok(r) => {
                    let _ = init_tx.send(Ok((
                        r.config().clone(),
                        r.lora_count(),
                        r.has_constrained_decoder(),
                        r.has_smart_punct() || r.has_eagle_ghost(),
                    )));
                    r
                }
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };

            let idle_limit = Duration::from_mins(5);
            let mut tier2_saved_spec: Option<(PathBuf, Tier2Config)> = None;
            let mut tier2_last_used = Instant::now();
            let mut metal_cache_dirty = false;
            let mut queue: VecDeque<ActorCmd> = VecDeque::with_capacity(16);
            loop {
                struct BusyGuard<'a>(&'a AtomicBool);
                impl Drop for BusyGuard<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                if queue.is_empty() {
                    let Some(next) = recv_next_cmd(
                        &mut reranker,
                        &cmd_rx,
                        idle_limit,
                        tier2_last_used,
                        &mut metal_cache_dirty,
                    ) else {
                        break;
                    };
                    queue.push_back(next);
                }
                metal_cache_dirty = true;
                // Drain all queued commands and coalesce superseded burst keystrokes in one pass
                // so no unrelated command (`Sync`, `ConfigureTier2`, `RouteATimedOrAsync`, etc.)
                // can ever be silently dropped!
                while let Ok(more) = cmd_rx.try_recv() {
                    queue.push_back(more);
                }
                coalesce_pending_cmds(&mut queue);
                let Some(cmd) = queue.pop_front() else {
                    continue;
                };

                busy_flag.store(true, Ordering::Release);
                let _busy_guard = BusyGuard(&busy_flag);
                let step_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut ctx = ActorStepCtx {
                        reranker: &mut reranker,
                        cmd_rx: &cmd_rx,
                        queue: &mut queue,
                        result_tx: &result_tx,
                        route_a_result_tx: &route_a_result_tx,
                        ghost_result_tx: &ghost_result_tx,
                        tier2_flag: &tier2_flag,
                        tier2_saved_spec: &mut tier2_saved_spec,
                        tier2_last_used: &mut tier2_last_used,
                        route_a_seq: &worker_route_a_seq,
                        tier2_changed_top1: &worker_tier2_changed,
                        wake_cb: &worker_wake_cb,
                    };
                    execute_actor_cmd(cmd, &mut ctx)
                }));
                match step_result {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(_) => {
                        eprintln!("chime-neural: recovered from panic inside MLX GPU worker step");
                    }
                }
            }
        });

        let (config, lora_count, has_constrained_decoder, has_neural_ghost) = init_rx
            .recv()
            .map_err(|e| NeuralError::Safetensors(format!("worker init channel closed: {e}")))??;

        Ok(Self {
            cmd_tx,
            result_rx,
            route_a_result_rx,
            ghost_result_rx,
            config,
            lora_count,
            has_constrained_decoder,
            has_neural_ghost,
            tier2_active,
            worker_busy,
            route_a_seq,
            tier2_changed_top1,
            wake_cb,
        })
    }

    /// Registers (or clears) a thread-safe push wakeup callback triggered whenever the GPU worker
    /// publishes an asynchronous rerank, Route A, Tier-2, or ghost result (`clade:RFC-64` M4.2).
    pub fn set_wake_callback(&self, cb: Option<AsyncWakeCallback>) {
        if let Ok(mut guard) = self.wake_cb.lock() {
            *guard = cb;
        }
    }

    /// Returns the total number of times Phase-2 Tier-2 reranking changed the Top-1 candidate.
    #[must_use]
    pub fn tier2_changed_top1_count(&self) -> u64 {
        self.tier2_changed_top1.load(Ordering::Relaxed)
    }

    /// Resets the worker's Tier-2 Top-1 change counter (used by benchmarks and diagnostics).
    pub fn reset_tier2_counters(&self) {
        self.tier2_changed_top1.store(0, Ordering::Relaxed);
    }

    /// Updates Route A [`BeamSearchConfig`] and [`ChannelConfig`] on the background GPU actor.
    pub fn set_search_config(
        &self,
        beam_cfg: crate::BeamSearchConfig,
        channel_cfg: crate::ChannelConfig,
    ) {
        let _ = self.cmd_tx.try_send(ActorCmd::SetSearchConfig {
            beam_cfg,
            channel_cfg,
        });
    }

    /// Preempts any in-flight asynchronous Route A beam search immediately (called on commit,
    /// cancel, session reset, or mid-syllable skip) so superseded keystrokes stop burning CPU/GPU.
    pub fn cancel_in_flight_route_a(&self) {
        self.route_a_seq.fetch_add(1, Ordering::AcqRel);
    }

    /// Returns `true` while the dedicated Metal GPU worker thread is actively executing a command.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.worker_busy.load(Ordering::Acquire)
    }

    /// Returns `true` when either `SmartPunctHead` or `EagleGhostHead` is loaded on the worker.
    #[must_use]
    pub const fn has_neural_ghost(&self) -> bool {
        self.has_neural_ghost
    }

    /// Enqueues a non-blocking, lowest-priority post-commit ghost suggestion job.
    #[must_use]
    pub fn try_submit_ghost(&self, job: GhostJob) -> bool {
        if !self.has_neural_ghost {
            return false;
        }
        self.cmd_tx.try_send(ActorCmd::Ghost(job)).is_ok()
    }

    /// Drains all completed post-commit ghost suggestions from the Metal GPU worker.
    #[must_use]
    pub fn drain_ghost_results(&self) -> Vec<GhostResult> {
        let mut out = Vec::new();
        while let Ok(res) = self.ghost_result_rx.try_recv() {
            out.push(res);
        }
        out
    }

    /// Hot-mounts or unloads an optional local Tier-2 MLX reranker (`Qwen3-1.7B/4B-Base` 4-bit) on
    /// the dedicated Metal GPU worker thread.
    ///
    /// # Errors
    ///
    /// Returns an error string if loading the Tier-2 model fails or the worker is disconnected.
    pub fn configure_tier2(
        &self,
        model_dir: Option<&Path>,
        config: Tier2Config,
    ) -> Result<bool, String> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send(ActorCmd::ConfigureTier2 {
                model_dir: model_dir.map(Path::to_path_buf),
                config,
                reply_tx: Some(reply_tx),
            })
            .map_err(|e| format!("worker channel closed: {e}"))?;
        reply_rx
            .recv()
            .map_err(|e| format!("tier2 reply channel closed: {e}"))?
    }

    /// Non-blocking fire-and-forget variant of [`Self::configure_tier2`] so UI / config reload
    /// paths never block the main thread waiting on Tier-2 weight loading (`clade:RFC-64` M1.3 /
    /// M4.2).
    pub fn configure_tier2_async(&self, model_dir: Option<&Path>, config: Tier2Config) {
        let _ = self.cmd_tx.try_send(ActorCmd::ConfigureTier2 {
            model_dir: model_dir.map(Path::to_path_buf),
            config,
            reply_tx: None,
        });
    }

    /// Returns `true` when an optional local Tier-2 reranker is currently mounted.
    #[must_use]
    pub fn has_tier2(&self) -> bool {
        self.tier2_active.load(Ordering::Relaxed)
    }

    /// Returns true if the loaded model bundle includes `token_pinyin.json` and supports Route A
    /// constrained autoregressive neural beam decoding.
    #[must_use]
    pub const fn has_constrained_decoder(&self) -> bool {
        self.has_constrained_decoder
    }

    /// Returns true if the loaded model bundle uses full-sentence Pinyin lookahead conditioning
    /// (`pinyin_char_v1`).
    #[must_use]
    pub fn is_pinyin_conditioned(&self) -> bool {
        self.config.is_pinyin_conditioned()
    }

    /// Runs Route A constrained autoregressive neural beam search (+ pure-Bayesian exact-lexicon
    /// hypothesis fusion) on the Metal GPU worker within `budget`.
    #[must_use]
    pub fn decode_route_a_with_budget(
        &self,
        req: RouteADecodeRequest,
        budget: Duration,
    ) -> Option<Vec<NeuralBeamCandidate>> {
        if !self.has_constrained_decoder {
            return None;
        }
        let (reply_tx, reply_rx) = flume::bounded(1);
        if matches!(
            self.cmd_tx
                .try_send(ActorCmd::RouteADecode { req, reply_tx }),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_))
        ) {
            return None;
        }
        reply_rx.recv_timeout(budget).ok()
    }

    /// Runs Route A on the Metal GPU worker with a short frame-0 `budget` (e.g. `12 ms`).
    /// If it finishes within `budget`, returns `Some(candidates)` synchronously; otherwise returns
    /// `None` immediately (keeping keystrokes ultra-snappy!) and delivers the finished candidates
    /// asynchronously via [`Self::drain_route_a_results`].
    #[must_use]
    pub fn decode_route_a_timed_or_async(
        &self,
        session_id: u64,
        generation_id: u64,
        req: RouteADecodeRequest,
        budget: Duration,
    ) -> Option<Vec<NeuralBeamCandidate>> {
        self.decode_route_a_timed_or_async_with_coalesce(
            session_id,
            generation_id,
            req,
            budget,
            Duration::ZERO,
        )
    }

    /// Variant of [`Self::decode_route_a_timed_or_async`] that also passes a burst-typing
    /// `coalesce` window: when `coalesce > 0`, the worker briefly waits before launching MLX graph
    /// construction so rapid consecutive keystrokes collapse into a single decode with zero wasted
    /// CPU/GPU work. Every call atomically advances `route_a_seq` to preempt any older in-flight
    /// beam search.
    #[must_use]
    pub fn decode_route_a_timed_or_async_with_coalesce(
        &self,
        session_id: u64,
        generation_id: u64,
        req: RouteADecodeRequest,
        budget: Duration,
        coalesce: Duration,
    ) -> Option<Vec<NeuralBeamCandidate>> {
        if !self.has_constrained_decoder {
            return None;
        }
        let seq = self.route_a_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let (sync_reply_tx, sync_reply_rx) = flume::bounded(1);
        if matches!(
            self.cmd_tx.try_send(ActorCmd::RouteATimedOrAsync {
                session_id,
                generation_id,
                seq,
                coalesce,
                dispatched_at: Instant::now(),
                req,
                sync_reply_tx,
            }),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_))
        ) {
            return None;
        }
        if budget.is_zero() {
            return None;
        }
        sync_reply_rx.recv_timeout(budget).ok()
    }

    /// Polls any completed asynchronous Route A decode results without blocking.
    #[must_use]
    pub fn drain_route_a_results(&self) -> Vec<RouteAResult> {
        self.route_a_result_rx.try_iter().collect()
    }

    /// Wakes any coalescing Route-A decode immediately (e.g. when the user hits Space or
    /// punctuation immediately after typing the last letter) and waits up to `timeout` for the
    /// matching `(session_id, generation_id)` result.
    #[must_use]
    pub fn flush_and_wait_route_a(
        &self,
        session_id: u64,
        generation_id: u64,
        timeout: Duration,
    ) -> Option<RouteAResult> {
        if !self.has_constrained_decoder {
            return None;
        }
        let _ = self.cmd_tx.try_send(ActorCmd::FlushRouteA);
        let deadline = Instant::now() + timeout;
        loop {
            while let Ok(res) = self.route_a_result_rx.try_recv() {
                if res.session_id == session_id && res.generation_id == generation_id {
                    return Some(res);
                }
            }
            let rem = deadline.checked_duration_since(Instant::now())?;
            if rem.is_zero() {
                return None;
            }
            match self.route_a_result_rx.recv_timeout(rem) {
                Ok(res) if res.session_id == session_id && res.generation_id == generation_id => {
                    return Some(res);
                }
                Ok(_) => {}
                Err(_) => return None,
            }
        }
    }

    /// Returns the loaded model hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Returns the number of mounted `Multi-LoRA` sidecar adapters.
    #[must_use]
    pub const fn lora_count(&self) -> usize {
        self.lora_count
    }

    /// Enqueues a Stage-2 rerank job without ever blocking the UI thread.
    #[must_use]
    pub fn submit(&self, job: RerankJob) -> bool {
        !matches!(
            self.cmd_tx.try_send(ActorCmd::Async(job)),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_))
        )
    }

    /// Submits a rerank job and waits up to `budget` (e.g., `10ms`) for an immediate Metal GPU
    /// result so 99% of keystrokes render Stage-2 contextually reranked candidates on frame 0!
    /// If the GPU exceeds `budget`, returns `None` and delivers the result asynchronously via
    /// [`Self::drain_results`].
    #[must_use]
    pub fn submit_with_budget(&self, job: RerankJob, budget: Duration) -> Option<Vec<f32>> {
        let (sync_reply_tx, sync_reply_rx) = flume::bounded(1);
        if matches!(
            self.cmd_tx
                .try_send(ActorCmd::TimedOrAsync { job, sync_reply_tx }),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_))
        ) {
            return None;
        }
        sync_reply_rx.recv_timeout(budget).ok()
    }

    /// Synchronously scores a candidate batch via the dedicated MLX Metal worker (used by CLI
    /// `eval`).
    #[must_use]
    pub fn score_sync(&self, left_context: &str, candidate_texts: &[String]) -> Vec<f32> {
        self.score_sync_with_app(left_context, "", candidate_texts)
    }

    /// Synchronously scores a candidate batch with `app_bundle_id` `Multi-LoRA` routing.
    #[must_use]
    pub fn score_sync_with_app(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
    ) -> Vec<f32> {
        self.score_sync_mode_with_timeout(left_context, app_bundle_id, candidate_texts, false, None)
    }

    /// Scores an open mid-sentence prefix batch (without right-boundary punctuation closure),
    /// optionally bounded by `timeout`.
    #[must_use]
    pub fn score_sync_mode_with_timeout(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        open_prefix: bool,
        timeout: Option<Duration>,
    ) -> Vec<f32> {
        let mode = if open_prefix {
            ScoringMode::BeamPrefixGuidance
        } else {
            ScoringMode::ClosedSentence
        };
        self.score_sync_scoring_mode(left_context, app_bundle_id, candidate_texts, mode, timeout)
    }

    /// Synchronously scores a candidate batch under an explicit [`ScoringMode`], optionally
    /// bounded by `timeout`.
    #[must_use]
    pub fn score_sync_scoring_mode(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        scoring_mode: ScoringMode,
        timeout: Option<Duration>,
    ) -> Vec<f32> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        let deadline = timeout.map(|d| Instant::now() + d);
        let cmd = ActorCmd::Sync {
            left_context: left_context.to_string(),
            app_bundle_id: app_bundle_id.to_string(),
            candidate_texts: candidate_texts.to_vec(),
            scoring_mode,
            deadline,
            reply_tx,
        };
        if let Some(dur) = timeout {
            if self.cmd_tx.try_send(cmd).is_err() {
                return vec![0.0; candidate_texts.len()];
            }
            reply_rx
                .recv_timeout(dur)
                .unwrap_or_else(|_| vec![0.0; candidate_texts.len()])
        } else {
            if self.cmd_tx.send(cmd).is_err() {
                return vec![0.0; candidate_texts.len()];
            }
            reply_rx
                .recv()
                .unwrap_or_else(|_| vec![0.0; candidate_texts.len()])
        }
    }

    /// Synchronously computes exact length-normalized per-character mean log-probabilities
    /// (`log P(text | left_context) / char_len`) via the warm `BI-12L` Metal worker.
    #[must_use]
    pub fn score_mean_char_logprob_sync(
        &self,
        left_context: &str,
        candidate_texts: &[String],
        timeout: Option<Duration>,
    ) -> Vec<Option<f32>> {
        if candidate_texts.is_empty() {
            return Vec::new();
        }
        let (reply_tx, reply_rx) = flume::bounded(1);
        let deadline = timeout.map(|d| Instant::now() + d);
        let cmd = ActorCmd::MeanCharLogProb {
            left_context: left_context.to_string(),
            candidate_texts: candidate_texts.to_vec(),
            deadline,
            reply_tx,
        };
        if let Some(dur) = timeout {
            if self.cmd_tx.try_send(cmd).is_err() {
                return vec![None; candidate_texts.len()];
            }
            reply_rx
                .recv_timeout(dur)
                .unwrap_or_else(|_| vec![None; candidate_texts.len()])
        } else {
            if self.cmd_tx.send(cmd).is_err() {
                return vec![None; candidate_texts.len()];
            }
            reply_rx
                .recv()
                .unwrap_or_else(|_| vec![None; candidate_texts.len()])
        }
    }

    /// Requests the dedicated Metal worker thread to drop transient KV/beam caches and release
    /// MLX cached Metal buffers back to macOS unified memory.
    pub fn trim_memory(&self) {
        let _ = self.cmd_tx.try_send(ActorCmd::TrimMemory);
    }

    /// Polls any completed Stage-2 rerank results without blocking.
    #[must_use]
    pub fn drain_results(&self) -> Vec<RerankResult> {
        self.result_rx.try_iter().collect()
    }
}

fn apply_configure_tier2(
    reranker: &mut SafetensorsReranker,
    flag: &AtomicBool,
    saved_spec: &mut Option<(PathBuf, Tier2Config)>,
    last_used: &mut Instant,
    model_dir: Option<&Path>,
    config: Tier2Config,
    reply_tx: Option<&Sender<Result<bool, String>>>,
) {
    let res = if let Some(dir) = model_dir {
        match reranker.attach_tier2(dir, config) {
            Ok(()) => {
                *saved_spec = Some((dir.to_path_buf(), config));
                *last_used = Instant::now();
                flag.store(true, Ordering::Relaxed);
                Ok(true)
            }
            Err(e) => {
                if !reranker.has_tier2() {
                    *saved_spec = None;
                }
                flag.store(reranker.has_tier2(), Ordering::Relaxed);
                Err(e.to_string())
            }
        }
    } else {
        reranker.detach_tier2();
        *saved_spec = None;
        flag.store(false, Ordering::Relaxed);
        Ok(false)
    };
    if let Some(tx) = reply_tx {
        let _ = tx.send(res);
    }
}

fn run_route_a_request(
    reranker: &mut SafetensorsReranker,
    req: &RouteADecodeRequest,
) -> Vec<NeuralBeamCandidate> {
    let dyn_ents = reranker.prepare_dynamic_entities(&req.dynamic_entities);
    let mut out = reranker.decode_constrained_with_proposals_and_entities(
        &req.left_context,
        &req.app_bundle_id,
        &req.raw_input,
        req.scheme,
        req.fuzzy,
        req.pangu_spacing,
        req.scoring_mode,
        req.beam_width,
        &req.extra_stage1_candidates,
        &dyn_ents,
    );
    crate::apply_session_entity_bonus(&req.session_entities, &mut out);
    out
}
fn run_route_a_tier1_only_cancellable(
    reranker: &mut SafetensorsReranker,
    req: &RouteADecodeRequest,
    cancel: Option<BeamCancelToken<'_>>,
) -> Vec<NeuralBeamCandidate> {
    if cancel.is_some_and(BeamCancelToken::is_cancelled) {
        return Vec::new();
    }
    let dyn_ents = reranker.prepare_dynamic_entities(&req.dynamic_entities);
    let mut out = reranker.decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
        &req.left_context,
        &req.app_bundle_id,
        &req.raw_input,
        req.scheme,
        req.fuzzy,
        req.pangu_spacing,
        req.scoring_mode,
        req.beam_width,
        &req.extra_stage1_candidates,
        &dyn_ents,
        cancel,
    );
    if cancel.is_some_and(BeamCancelToken::is_cancelled) {
        return Vec::new();
    }
    crate::apply_session_entity_bonus(&req.session_entities, &mut out);
    out
}

struct ActorStepCtx<'a> {
    reranker: &'a mut SafetensorsReranker,
    cmd_rx: &'a Receiver<ActorCmd>,
    queue: &'a mut VecDeque<ActorCmd>,
    result_tx: &'a Sender<RerankResult>,
    route_a_result_tx: &'a Sender<RouteAResult>,
    ghost_result_tx: &'a Sender<GhostResult>,
    tier2_flag: &'a AtomicBool,
    tier2_saved_spec: &'a mut Option<(PathBuf, Tier2Config)>,
    tier2_last_used: &'a mut Instant,
    route_a_seq: &'a AtomicU64,
    tier2_changed_top1: &'a AtomicU64,
    wake_cb: &'a Mutex<Option<AsyncWakeCallback>>,
}

impl ActorStepCtx<'_> {
    fn notify_wake(&self) {
        let cb = self.wake_cb.lock().ok().and_then(|g| g.clone());
        if let Some(f) = cb {
            f();
        }
    }
}

/// Coalesces burst keystroke commands in `queue` without ever dropping unrelated command classes:
/// - Keeps only the newest `Async`/`TimedOrAsync` rerank job (preserving relative order).
/// - Keeps only the newest `RouteADecode` and newest `RouteATimedOrAsync`.
/// - Keeps only the newest `Ghost` job, and drops `Ghost` completely if any higher-priority typing
///   command is queued.
/// - Preserves every `Sync`, `MeanCharLogProb`, and `ConfigureTier2` in arrival order.
fn coalesce_pending_cmds(queue: &mut VecDeque<ActorCmd>) {
    if queue.len() <= 1 {
        return;
    }
    let mut last_rerank: Option<usize> = None;
    let mut last_route_a_sync: Option<usize> = None;
    let mut last_route_a_timed: Option<usize> = None;
    let mut last_flush: Option<usize> = None;
    let mut last_ghost: Option<usize> = None;
    let mut has_typing_cmd = false;

    for (idx, cmd) in queue.iter().enumerate() {
        match cmd {
            ActorCmd::Async(_) | ActorCmd::TimedOrAsync { .. } => {
                last_rerank = Some(idx);
                has_typing_cmd = true;
            }
            ActorCmd::RouteADecode { .. } => {
                last_route_a_sync = Some(idx);
                has_typing_cmd = true;
            }
            ActorCmd::RouteATimedOrAsync { .. } => {
                last_route_a_timed = Some(idx);
                has_typing_cmd = true;
            }
            ActorCmd::FlushRouteA => {
                last_flush = Some(idx);
            }
            ActorCmd::Ghost(_) => {
                last_ghost = Some(idx);
            }
            ActorCmd::Sync { .. }
            | ActorCmd::MeanCharLogProb { .. }
            | ActorCmd::ConfigureTier2 { .. }
            | ActorCmd::SetSearchConfig { .. }
            | ActorCmd::TrimMemory => {}
        }
    }

    let flush_newest_route_a = last_route_a_timed
        .zip(last_flush)
        .is_some_and(|(ra_idx, fl_idx)| fl_idx > ra_idx);
    if flush_newest_route_a
        && let Some(ra_idx) = last_route_a_timed
        && let Some(ActorCmd::RouteATimedOrAsync { coalesce, .. }) = queue.get_mut(ra_idx)
    {
        *coalesce = Duration::ZERO;
    }

    let mut keep_idx = 0usize;
    queue.retain(|cmd| {
        let idx = keep_idx;
        keep_idx += 1;
        match cmd {
            ActorCmd::Async(_) | ActorCmd::TimedOrAsync { .. } => last_rerank == Some(idx),
            ActorCmd::RouteADecode { .. } => last_route_a_sync == Some(idx),
            ActorCmd::RouteATimedOrAsync { .. } => last_route_a_timed == Some(idx),
            ActorCmd::FlushRouteA => false,
            ActorCmd::Ghost(_) => !has_typing_cmd && last_ghost == Some(idx),
            ActorCmd::Sync { .. }
            | ActorCmd::MeanCharLogProb { .. }
            | ActorCmd::ConfigureTier2 { .. }
            | ActorCmd::SetSearchConfig { .. }
            | ActorCmd::TrimMemory => true,
        }
    });
}

fn recv_next_cmd(
    reranker: &mut SafetensorsReranker,
    cmd_rx: &Receiver<ActorCmd>,
    idle_limit: Duration,
    tier2_last_used: Instant,
    metal_cache_dirty: &mut bool,
) -> Option<ActorCmd> {
    const METAL_IDLE_TRIM: Duration = Duration::from_secs(10);
    loop {
        if *metal_cache_dirty {
            let wait = if reranker.has_tier2() {
                idle_limit
                    .saturating_sub(tier2_last_used.elapsed())
                    .min(METAL_IDLE_TRIM)
            } else {
                METAL_IDLE_TRIM
            };
            match cmd_rx.recv_timeout(wait) {
                Ok(c) => return Some(c),
                Err(flume::RecvTimeoutError::Timeout) => {
                    reranker.trim_memory();
                    *metal_cache_dirty = false;
                    if reranker.has_tier2() && tier2_last_used.elapsed() >= idle_limit {
                        reranker.detach_tier2();
                    }
                }
                Err(flume::RecvTimeoutError::Disconnected) => return None,
            }
        } else if reranker.has_tier2() {
            let elapsed = tier2_last_used.elapsed();
            if elapsed >= idle_limit {
                reranker.detach_tier2();
                reranker.trim_memory();
                continue;
            }
            match cmd_rx.recv_timeout(idle_limit.saturating_sub(elapsed)) {
                Ok(c) => return Some(c),
                Err(flume::RecvTimeoutError::Timeout) => {
                    // Auto-unload optional Tier-2 after 5 min idle to reclaim unified memory.
                    reranker.detach_tier2();
                    reranker.trim_memory();
                }
                Err(flume::RecvTimeoutError::Disconnected) => return None,
            }
        } else {
            return cmd_rx.recv().ok();
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn execute_route_a_timed(
    session_id: u64,
    generation_id: u64,
    seq: u64,
    coalesce: Duration,
    dispatched_at: Instant,
    req: &RouteADecodeRequest,
    sync_reply_tx: &Sender<Vec<NeuralBeamCandidate>>,
    ctx: &mut ActorStepCtx<'_>,
) -> bool {
    let cancel = BeamCancelToken::new(ctx.route_a_seq, seq);
    if cancel.is_cancelled() {
        return false;
    }

    // Optional burst-typing coalesce window: wait briefly before building any MLX graph so rapid
    // consecutive keystrokes or incomplete mid-syllable states collapse with ZERO CPU/GPU work.
    if !coalesce.is_zero() {
        let deadline = dispatched_at + coalesce;
        while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
            if remaining.is_zero() {
                break;
            }
            match ctx.cmd_rx.recv_timeout(remaining) {
                Ok(ActorCmd::FlushRouteA) | Err(flume::RecvTimeoutError::Timeout) => break,
                Ok(next_cmd) => {
                    ctx.queue.push_back(next_cmd);
                    if cancel.is_cancelled() {
                        return false;
                    }
                }
                Err(flume::RecvTimeoutError::Disconnected) => return true,
            }
        }
        if cancel.is_cancelled() {
            return false;
        }
    }

    // Phase 1: emit fast Tier-1 Route A candidates immediately (0 ms Tier-2 blocking!) with
    // lock-free mid-beam preemption whenever a newer keystroke arrives.
    // Measure `elapsed_ms` from post-coalesce execution start so intentional burst-typing
    // coalescing (`95..=215 ms`) never trips the downstream anti-jitter freeze guard and drops
    // the very Route A neural result we scheduled!
    let exec_started_at = Instant::now();
    let mut out = run_route_a_tier1_only_cancellable(ctx.reranker, req, Some(cancel));
    if cancel.is_cancelled() {
        return false;
    }
    if sync_reply_tx.send(out.clone()).is_err() {
        let elapsed_ms = u64::try_from(exec_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        if ctx
            .route_a_result_tx
            .try_send(RouteAResult {
                session_id,
                generation_id,
                candidates: out.clone(),
                elapsed_ms,
                is_tier2: false,
            })
            .is_ok()
        {
            ctx.notify_wake();
        }
    }
    // Phase 2 (Two-Tier typing-pause debounce + lazy wake after idle unload): skip Tier-2
    // immediately if another command is already queued or arrives within 80 ms!
    let can_tier2 = ctx.queue.is_empty()
        && if ctx.reranker.has_tier2() {
            ctx.reranker.should_escalate_tier2(&out)
        } else if let Some((_, cfg)) = ctx.tier2_saved_spec.as_ref() {
            out.len() >= 2 && (out[0].score - out[1].score) < cfg.margin_threshold
        } else {
            false
        };
    if !can_tier2 {
        return false;
    }
    match ctx.cmd_rx.recv_timeout(Duration::from_millis(80)) {
        Ok(next_cmd) => {
            ctx.queue.push_back(next_cmd);
            false
        }
        Err(flume::RecvTimeoutError::Timeout) => {
            let tier2_started_at = Instant::now();
            if !ctx.reranker.has_tier2()
                && let Some((ref dir, cfg)) = *ctx.tier2_saved_spec
            {
                let _ = ctx.reranker.attach_tier2(dir, cfg);
            }
            *ctx.tier2_last_used = Instant::now();
            let prev_top = out.first().map(|c| c.text.clone());
            if ctx.reranker.rerank_with_tier2(
                &req.left_context,
                &req.raw_input,
                req.scheme,
                req.scoring_mode,
                &mut out,
            ) && out.first().map(|c| c.text.as_str()) != prev_top.as_deref()
            {
                ctx.tier2_changed_top1.fetch_add(1, Ordering::Relaxed);
                // Measure `elapsed_ms` from Tier-2 execution start (not `dispatched_at`) so the
                // intentional 95..215 ms burst coalesce + 80 ms pause debounce never causes the
                // anti-jitter freeze guard to discard Tier-2's upgrade (`clade:RFC-64` M1.1).
                let _ = dispatched_at;
                let elapsed_ms =
                    u64::try_from(tier2_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
                if ctx
                    .route_a_result_tx
                    .try_send(RouteAResult {
                        session_id,
                        generation_id,
                        candidates: out,
                        elapsed_ms,
                        is_tier2: true,
                    })
                    .is_ok()
                {
                    ctx.notify_wake();
                }
            }
            false
        }
        Err(flume::RecvTimeoutError::Disconnected) => true,
    }
}

fn execute_rerank_job(
    job: &RerankJob,
    sync_reply_tx: Option<&Sender<Vec<f32>>>,
    ctx: &mut ActorStepCtx<'_>,
) {
    let bonuses = ctx.reranker.score_candidates_with_scoring_mode(
        &job.left_context,
        &job.app_bundle_id,
        &job.candidate_texts,
        job.scoring_mode,
    );
    if let Some(tx) = sync_reply_tx
        && tx.send(bonuses.clone()).is_ok()
    {
        return;
    }
    let elapsed_ms = u64::try_from(job.dispatched_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    if ctx
        .result_tx
        .try_send(RerankResult {
            session_id: job.session_id,
            generation_id: job.generation_id,
            bonus_scores: bonuses,
            elapsed_ms,
        })
        .is_ok()
    {
        ctx.notify_wake();
    }
}

#[allow(clippy::too_many_lines)]
fn execute_actor_cmd(cmd: ActorCmd, ctx: &mut ActorStepCtx<'_>) -> bool {
    match cmd {
        ActorCmd::Async(job) => execute_rerank_job(&job, None, ctx),
        ActorCmd::TimedOrAsync { job, sync_reply_tx } => {
            execute_rerank_job(&job, Some(&sync_reply_tx), ctx);
        }
        ActorCmd::Sync {
            left_context,
            app_bundle_id,
            candidate_texts,
            scoring_mode,
            deadline,
            reply_tx,
        } => {
            // Skip expired/disconnected caller requests immediately (`clade:RFC-64` M4.2).
            if reply_tx.is_disconnected() || deadline.is_some_and(|d| Instant::now() >= d) {
                return false;
            }
            let bonuses = ctx.reranker.score_candidates_with_scoring_mode(
                &left_context,
                &app_bundle_id,
                &candidate_texts,
                scoring_mode,
            );
            let _ = reply_tx.send(bonuses);
        }
        ActorCmd::MeanCharLogProb {
            left_context,
            candidate_texts,
            deadline,
            reply_tx,
        } => {
            if reply_tx.is_disconnected() || deadline.is_some_and(|d| Instant::now() >= d) {
                return false;
            }
            let scores = ctx
                .reranker
                .score_mean_char_logprob(&left_context, &candidate_texts);
            let _ = reply_tx.send(scores);
        }
        ActorCmd::RouteADecode { req, reply_tx } => {
            let out = run_route_a_request(ctx.reranker, &req);
            let _ = reply_tx.send(out);
        }
        ActorCmd::RouteATimedOrAsync {
            session_id,
            generation_id,
            seq,
            coalesce,
            dispatched_at,
            req,
            sync_reply_tx,
        } => {
            return execute_route_a_timed(
                session_id,
                generation_id,
                seq,
                coalesce,
                dispatched_at,
                &req,
                &sync_reply_tx,
                ctx,
            );
        }
        ActorCmd::FlushRouteA => {}
        ActorCmd::TrimMemory => {
            ctx.reranker.trim_memory();
        }
        ActorCmd::SetSearchConfig {
            beam_cfg,
            channel_cfg,
        } => {
            ctx.reranker.set_beam_config(beam_cfg);
            ctx.reranker.set_channel_config(channel_cfg);
        }
        ActorCmd::Ghost(job) => {
            // Brief 60 ms pause debounce before firing lowest-priority post-commit ghost inference
            // so continuous multi-sentence typing skips wasted MLX work whenever the user begins
            // typing the next sentence immediately after pressing Space.
            if !ctx.queue.is_empty() {
                return false;
            }
            match ctx.cmd_rx.recv_timeout(Duration::from_millis(60)) {
                Ok(next_cmd) => {
                    ctx.queue.push_back(next_cmd);
                    return false;
                }
                Err(flume::RecvTimeoutError::Disconnected) => return true,
                Err(flume::RecvTimeoutError::Timeout) => {}
            }
            if let Some(ghost_text) = ctx.reranker.predict_post_commit_ghost(
                &job.left_context,
                job.enable_eagle,
                job.enable_smart_punct,
            ) && ctx
                .ghost_result_tx
                .try_send(GhostResult {
                    session_id: job.session_id,
                    generation_id: job.generation_id,
                    ghost_text,
                })
                .is_ok()
            {
                ctx.notify_wake();
            }
        }
        ActorCmd::ConfigureTier2 {
            model_dir,
            config,
            reply_tx,
        } => {
            apply_configure_tier2(
                ctx.reranker,
                ctx.tier2_flag,
                ctx.tier2_saved_spec,
                ctx.tier2_last_used,
                model_dir.as_deref(),
                config,
                reply_tx.as_ref(),
            );
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_job(gen_id: u64) -> RerankJob {
        RerankJob {
            session_id: 1,
            generation_id: gen_id,
            left_context: String::new(),
            app_bundle_id: String::new(),
            candidate_texts: Vec::new(),
            scoring_mode: ScoringMode::ClosedSentence,
            dispatched_at: Instant::now(),
        }
    }

    fn dummy_route_a(input: &str) -> RouteADecodeRequest {
        RouteADecodeRequest {
            app_bundle_id: String::new(),
            left_context: String::new(),
            raw_input: input.to_string(),
            scheme: ShuangpinScheme::Full,
            fuzzy: FuzzyConfig::default(),
            pangu_spacing: true,
            scoring_mode: ScoringMode::ClosedSentence,
            beam_width: 8,
            extra_stage1_candidates: Vec::new(),
            dynamic_entities: Vec::new(),
            session_entities: Vec::new(),
        }
    }

    #[test]
    fn coalesce_preserves_distinct_classes_and_preempts_ghost() {
        let (r_tx1, _r_rx1) = flume::bounded(1);
        let (r_tx2, _r_rx2) = flume::bounded(1);
        let (ra_tx, _ra_rx) = flume::bounded(1);
        let mut q = VecDeque::from([
            ActorCmd::Ghost(GhostJob {
                session_id: 1,
                generation_id: 1,
                left_context: "a".into(),
                enable_eagle: true,
                enable_smart_punct: true,
            }),
            ActorCmd::RouteADecode {
                req: dummy_route_a("ni"),
                reply_tx: r_tx1,
            },
            ActorCmd::Async(dummy_job(10)),
            ActorCmd::RouteADecode {
                req: dummy_route_a("nihao"),
                reply_tx: r_tx2,
            },
            ActorCmd::RouteATimedOrAsync {
                session_id: 1,
                generation_id: 20,
                seq: 1,
                coalesce: Duration::ZERO,
                dispatched_at: Instant::now(),
                req: dummy_route_a("nihaoma"),
                sync_reply_tx: ra_tx,
            },
            ActorCmd::Async(dummy_job(11)),
        ]);

        coalesce_pending_cmds(&mut q);

        // Ghost was preempted; newest RouteADecode ("nihao"), RouteATimedOrAsync (gen 20), and
        // newest Async (gen 11) all survive with zero silent drops!
        assert_eq!(q.len(), 3);
        assert!(matches!(&q[0], ActorCmd::RouteADecode { req, .. } if req.raw_input == "nihao"));
        assert!(matches!(
            &q[1],
            ActorCmd::RouteATimedOrAsync {
                generation_id: 20,
                ..
            }
        ));
        assert!(matches!(&q[2], ActorCmd::Async(j) if j.generation_id == 11));
    }

    #[test]
    fn cancel_token_preempts_when_sequence_advances() {
        let seq = AtomicU64::new(7);
        let tok = BeamCancelToken::new(&seq, 7);
        assert!(!tok.is_cancelled());
        seq.fetch_add(1, Ordering::AcqRel);
        assert!(tok.is_cancelled());
    }
}
