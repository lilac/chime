//! Chime IME core session state machine, bounded LRU session pool, smart Chinese punctuation,
//! step-by-step partial selection, candidate paging, `Tab` typo rollback, and Stage-2 async
//! reranking.

#![forbid(unsafe_code)]

pub mod config;
pub mod datetime;
pub mod emoji;
pub mod key;
pub mod metrics;
pub mod personalize;
pub mod punctuation;
#[cfg(feature = "neural-mlx")]
mod route_a;
pub mod sanitize;
pub mod tuning;
mod voice_bridge;

use std::{
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

#[cfg(feature = "neural-mlx")]
use chime_decoder::apply_anti_jitter_freeze_window;
pub use chime_decoder::{Candidate, NeuralReranker};
use chime_decoder::{DecodeContext, IncrementalDecodeCache, LatticeDecoder, MatchKind};
use chime_lexicon::{
    CompiledDictBuilder, EnglishEditKind, Lexicon, TypingSample, UserStore,
    import_macos_text_replacements, parse_bdict_bytes, parse_rime_dict_yaml, parse_scel_bytes,
    parse_tsv_dict,
};
pub use chime_lexicon::{UserSyncImportReport, UserSyncSnapshot};
#[cfg(feature = "neural-mlx")]
pub use chime_neural::AsyncWakeCallback;
#[cfg(feature = "neural-mlx")]
use chime_neural::{AsyncRerankHandle, LoraMountSpec, Tier2Config};
use chime_phonetics::{ShuangpinScheme, char_tone_mask_for_syllable, format_segmented_preedit};
pub use chime_phonetics::{TouchKeyAlt, TouchKeyHint};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::voice_bridge::find_phonetic_repair_span;
pub use crate::{
    config::{
        CandidateLayout, CandidateTheme, ChimeConfig, ConfigError, EnglishToggleKey,
        ShiftCommitMode, VoiceConfig,
    },
    key::{KeyEvent, VirtualKey},
    metrics::{RuntimeCounters, RuntimeCountersSnapshot},
    personalize::{
        ImePackManifest, InstalledImePack, PackBuildOptions, PersonalizeError, TrainingRecord,
        build_colab_training_jsonl, build_imepack_dir, build_imepack_v2, discover_installed_packs,
        install_imepack_dir,
    },
    punctuation::PunctuationState,
    sanitize::{SanitizeReport, sanitize_corpus_text},
    tuning::{
        EntityTuningConfig, FusionWeightsConfig, MergeTuningConfig, TimingBudgetConfig,
        TuningConfig,
    },
};

/// Maximum concurrent sessions retained in Rust regardless of leaked `IMKInputController` shells.
pub const MAX_ACTIVE_SESSIONS: usize = 32;

/// Errors raised when importing external dictionaries/packs or reloading `ChimeEngine`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EngineError {
    /// Configuration error.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// Lexicon / `SQLite` / `mmap` error.
    #[error(transparent)]
    Lexicon(#[from] chime_lexicon::LexiconError),
    /// Neural model load error.
    #[cfg(feature = "neural-mlx")]
    #[error(transparent)]
    Neural(#[from] chime_neural::NeuralError),
    /// Personalization pack error.
    #[error(transparent)]
    Personalize(#[from] PersonalizeError),
    /// I/O error.
    #[error("engine I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Snapshot returned synchronously (<2ms) to the Swift UI on every keystroke or navigation action.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct EngineResponse {
    /// True if the IME consumed the keystroke; false if `macOS` should pass it to the client app.
    pub handled: bool,
    /// Text to commit immediately to `NSTextInputClient.insertText`.
    pub committed_text: String,
    /// Formatted inline marked preedit text (`今天 wo'men` or `ni'hao`).
    pub preedit_text: String,
    /// Current page of ranked candidates for the non-activating `NSPanel`.
    pub candidates: Vec<Candidate>,
    /// Highlighted candidate index (`0..candidates.len()`) within the current page.
    pub highlighted_index: usize,
    /// Current 0-based page index.
    pub page_index: usize,
    /// Total number of candidate pages available.
    pub total_pages: usize,
    /// Total number of ranked candidates available across all pages (`0` when not composing).
    #[serde(default)]
    pub total_candidates: usize,
    /// Per-candidate 4-bit Mandarin tone mask for the candidate's leading CJK character
    /// (`bit 0` = tone 1 .. `bit 3` = tone 4; `0` for non-CJK/neutral), aligned 1:1 with
    /// `candidates`.
    #[serde(default)]
    pub candidate_tones: Vec<u8>,
    /// True when inline English pass-through mode is toggled on.
    pub inline_english_mode: bool,
    /// True when Chinese full-width smart punctuation (`。，`) is active (`false` = ASCII `.,`).
    pub chinese_punctuation: bool,
    /// True when the candidate panel is expanded into the `5x5` 2D grid (`↓` key).
    pub grid_expanded: bool,
    /// Next-clause contextual auto-completion preview (`⇥ ，千金散尽还复来`) ready for `Tab`.
    pub ghost_text: String,
    /// Candidate window layout orientation (`horizontal` or `vertical`).
    pub candidate_layout: CandidateLayout,
    /// Candidate font size in points (`13..=20`).
    pub candidate_font_size: u32,
    /// Whether to display a brief HUD badge near the cursor on mode/punctuation switch.
    pub show_status_toast: bool,
    /// Number of characters immediately preceding the cursor to replace when committing an inline
    /// `En`-mode spelling correction or `Backspace` undo (`0` for normal insertion).
    #[serde(default)]
    pub replace_prev_chars: usize,
    /// Optional custom status toast text (e.g. `"teh → the"` or `"已撤回 → teh"`).
    #[serde(default)]
    pub toast_override: String,
    /// Monotonic keystroke generation ID for anti-jitter async rerank validation.
    pub generation_id: u64,
}

/// Lazy slice of ranked candidates returned for continuous mobile scrolling without serializing
/// hundreds of rare characters on every keystroke.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CandidateSliceResponse {
    /// Starting 0-based global candidate index of `candidates`.
    pub offset: usize,
    /// Total number of ranked candidates currently available in the active session.
    pub total_candidates: usize,
    /// Ranked candidate slice covering `offset..offset + candidates.len()`.
    pub candidates: Vec<Candidate>,
    /// Per-candidate 4-bit Mandarin tone mask (`bit 0` = tone 1 .. `bit 3` = tone 4; `0` for
    /// non-CJK/neutral), aligned 1:1 with `candidates`.
    #[serde(default)]
    pub candidate_tones: Vec<u8>,
}

/// Summary of a single mounted `.imepack` cartridge reported to the `macOS` Preferences window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPackSummary {
    /// Canonical cartridge slug (`"classics-poetry"`, `"tech-developer"`, …).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Installed cartridge version string.
    pub version: String,
    /// True if this cartridge mounts a `LoRA` adapter onto Metal GPU.
    pub has_lora: bool,
}

/// Runtime status summary displayed in the `macOS` Preferences window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatus {
    /// Active keyboard scheme name.
    pub scheme: ShuangpinScheme,
    /// Total indexed Pinyin reading groups across static + user layers.
    pub pinyin_keys: usize,
    /// Total word entries across static + user layers.
    pub word_entries: usize,
    /// Learned user habits in `SQLite` WAL store.
    pub learned_habits: usize,
    /// True if a Stage-2 `Safetensors` neural reranker is active.
    pub neural_loaded: bool,
    /// True if an optional local Tier-2 MLX reranker (`Qwen3-1.7B/4B-Base` 4-bit) is mounted.
    #[serde(default)]
    pub tier2_loaded: bool,
    /// Resolved path of the mounted or detected local Tier-2 model directory, if any.
    #[serde(default)]
    pub tier2_model_dir: String,
    /// Number of installed `.imepack` cartridges mounted from `packs/`.
    #[serde(default)]
    pub installed_packs: usize,
    /// Number of active `Multi-LoRA` sidecar adapters mounted on Metal GPU.
    #[serde(default)]
    pub active_loras: usize,
    /// Detailed metadata for each mounted `.imepack` cartridge.
    #[serde(default)]
    pub pack_details: Vec<InstalledPackSummary>,
}

#[derive(Debug, Clone)]
struct EnAutoCorrectUndo {
    original_word: String,
    emitted_chars: usize,
}

#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
struct InputSession {
    id: u64,
    app_bundle_id: String,
    inline_english_mode: bool,
    /// Already-selected prefix words during step-by-step sentence composition.
    partial_prefix: String,
    /// Full original raw keys accumulated for the current sentence (for habit learning).
    full_sentence_keys: String,
    /// Remaining unconsumed raw ASCII keys.
    raw_buffer: String,
    /// Per-byte 2D touch-zone neighbor hints aligned 1:1 with `raw_buffer`.
    touch_hints: Vec<TouchKeyHint>,
    left_context: String,
    /// Trailing text immediately after the cursor (`clade:RFC-64` M2.6) used to switch mid-line
    /// insertion into `ScoringMode::OpenContextual`.
    right_context: String,
    last_committed_char: Option<char>,
    punctuation: PunctuationState,
    all_candidates: Vec<Candidate>,
    selected_global_idx: usize,
    grid_expanded: bool,
    /// True once the user explicitly interacts with the candidate bar (arrow keys, Tab, paging,
    /// grid expansion, or picking a partial prefix) in the current composition — locks candidates
    /// so background neural rerankers NEVER rewrite or swap out a manually selected word.
    user_touched_candidates: bool,
    ghost_suggestion: Option<String>,
    ghost_dismissed: bool,
    /// Optional untyped prefix/verse completion (`MatchKind::Completion`) extracted strictly OUT
    /// of `all_candidates` so Space / `1..9` / mouse selection NEVER commit untyped characters;
    /// accepted exclusively when the user explicitly presses `Tab`.
    tab_completion: Option<Candidate>,
    last_committed_word: String,
    typo_rollback_prev_idx: Option<usize>,
    last_auto_committed: Option<(String, String)>,
    en_word_buffer: String,
    en_token_tainted: bool,
    en_last_autocorrect: Option<EnAutoCorrectUndo>,
    en_suppressed_words: Vec<String>,
    decode_cache: IncrementalDecodeCache,
    generation_id: u64,
    /// Timestamp of the previous keystroke recompute in the current composition (for burst-typing
    /// CPU throttling).
    #[cfg(feature = "neural-mlx")]
    last_recompute_at: Option<Instant>,
    /// Exponential moving average of inter-keystroke gaps (ms) within the current continuous
    /// sentence, adapting the Route-A coalesce window to each user's real typing cadence.
    #[cfg(feature = "neural-mlx")]
    ema_key_gap_ms: f32,
    /// Raw buffer length at the last un-coalesced Route A checkpoint so long continuous sentences
    /// periodically warm `RouteABeamCache` every ~22 canonical bytes while coalescing intermediate
    /// burst keystrokes.
    #[cfg(feature = "neural-mlx")]
    last_route_a_checkpoint_len: usize,
    /// Generation ID of an in-flight/coalescing asynchronous Route-A decode that has not yet been
    /// merged into `all_candidates` (flushed immediately if the user commits candidate #0 via
    /// Space or punctuation before the coalesce timer expires).
    #[cfg(feature = "neural-mlx")]
    pending_route_a_gen: Option<u64>,
    #[cfg(feature = "neural-mlx")]
    pending_tier2_gen: Option<u64>,
    /// Most recent finalized voice dictation commit `(text, epoch_secs)` for passive keyboard
    /// retype correction learning and unified rolling context.
    last_voice_commit: Option<(String, u64)>,
    /// Row ID of the most recent `voice_debug_log` entry for linking cross-modal repairs.
    last_voice_log_id: i64,
}

impl InputSession {
    fn new(id: u64, app_bundle_id: String) -> Self {
        Self {
            id,
            app_bundle_id,
            inline_english_mode: false,
            partial_prefix: String::new(),
            full_sentence_keys: String::new(),
            raw_buffer: String::new(),
            touch_hints: Vec::new(),
            left_context: String::new(),
            right_context: String::new(),
            last_committed_char: None,
            punctuation: PunctuationState::default(),
            all_candidates: Vec::new(),
            selected_global_idx: 0,
            grid_expanded: false,
            user_touched_candidates: false,
            ghost_suggestion: None,
            ghost_dismissed: false,
            tab_completion: None,
            last_committed_word: String::new(),
            typo_rollback_prev_idx: None,
            last_auto_committed: None,
            en_word_buffer: String::new(),
            en_token_tainted: false,
            en_last_autocorrect: None,
            en_suppressed_words: Vec::new(),
            decode_cache: IncrementalDecodeCache::default(),
            generation_id: 0,
            #[cfg(feature = "neural-mlx")]
            last_recompute_at: None,
            #[cfg(feature = "neural-mlx")]
            ema_key_gap_ms: 0.0,
            #[cfg(feature = "neural-mlx")]
            last_route_a_checkpoint_len: 0,
            #[cfg(feature = "neural-mlx")]
            pending_route_a_gen: None,
            #[cfg(feature = "neural-mlx")]
            pending_tier2_gen: None,
            last_voice_commit: None,
            last_voice_log_id: 0,
        }
    }

    fn clear_en_tracking(&mut self) {
        self.en_word_buffer.clear();
        self.en_token_tainted = false;
        self.en_last_autocorrect = None;
    }

    fn pop_left_context_chars(&mut self, count: usize) {
        for _ in 0..count {
            self.left_context.pop();
        }
        self.last_committed_char = self.left_context.chars().last();
    }

    fn is_composing(&self) -> bool {
        !self.raw_buffer.is_empty() || !self.partial_prefix.is_empty()
    }

    fn clear_composing(&mut self) {
        self.partial_prefix.clear();
        self.full_sentence_keys.clear();
        self.raw_buffer.clear();
        self.touch_hints.clear();
        self.all_candidates.clear();
        self.tab_completion = None;
        self.selected_global_idx = 0;
        self.grid_expanded = false;
        self.user_touched_candidates = false;
        self.typo_rollback_prev_idx = None;
        self.decode_cache.clear();
        #[cfg(feature = "neural-mlx")]
        {
            self.last_recompute_at = None;
            self.ema_key_gap_ms = 0.0;
            self.last_route_a_checkpoint_len = 0;
            self.pending_route_a_gen = None;
            self.pending_tier2_gen = None;
        }
    }

    fn record_emitted_text(&mut self, emitted: &str) {
        if let Some(last_ch) = emitted.chars().last() {
            self.last_committed_char = Some(last_ch);
        }
        self.left_context.push_str(emitted);
        if self.left_context.chars().count() > 128 {
            self.left_context = self
                .left_context
                .chars()
                .rev()
                .take(128)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
        }
    }
}

/// RAM-only live screen/window/clipboard or explicit-correction entity shared across Keyboard
/// (Stage-1 + Route A) and Voice (`PhoneticRAG` + Pass 1).
#[derive(Debug, Clone)]
struct LiveContextEntity {
    surface: String,
    compact_key: String,
    is_ascii: bool,
    /// Owning app bundle ID for passive screen/AX captures; empty string for explicit user
    /// corrections (which remain globally available across apps).
    app_bundle_id: String,
    last_seen: Instant,
}

/// Appends `text` into a per-app RAM-only block-sliding window (`MAX_CHARS = 1200`, `20 min` TTL).
///
/// Crucially, this uses **block-sliding compaction** rather than per-turn FIFO trimming: the buffer
/// grows strictly append-only up to `1200` chars (so downstream GPU KV Prefix Caching hits 100%
/// LCP on every consecutive turn), and ONLY when exceeding `1200` chars does it drop the oldest
/// half down to `~600` chars aligned cleanly on a `\n` turn boundary.
fn append_block_sliding_window(
    store: &mut HashMap<String, (String, Instant)>,
    app_bundle_id: &str,
    text: &str,
) {
    const MAX_WINDOW_CHARS: usize = 1200;
    const COMPACT_TARGET_CHARS: usize = 600;
    let now = Instant::now();
    let entry = store
        .entry(app_bundle_id.to_string())
        .or_insert_with(|| (String::new(), now));
    if now.saturating_duration_since(entry.1) >= Duration::from_mins(20) {
        entry.0.clear();
    }
    entry.0.push_str(text);
    let char_cnt = entry.0.chars().count();
    if char_cnt > MAX_WINDOW_CHARS {
        let min_drop_chars = char_cnt.saturating_sub(COMPACT_TARGET_CHARS);
        let fallback_byte = entry
            .0
            .char_indices()
            .nth(min_drop_chars)
            .map_or(entry.0.len(), |(b, _)| b);
        // Prefer cutting cleanly right after a `\n` turn boundary near the midpoint.
        let cut_byte = entry.0[fallback_byte..]
            .find('\n')
            .map(|rel| fallback_byte + rel + 1)
            .filter(|&b| b < entry.0.len())
            .unwrap_or(fallback_byte);
        entry.0.drain(..cut_byte);
    }
    entry.1 = now;
}

#[cfg(feature = "neural-mlx")]
#[derive(Default)]
struct AsyncWakeSlot(Option<AsyncWakeCallback>);

#[cfg(feature = "neural-mlx")]
impl std::fmt::Debug for AsyncWakeSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("AsyncWakeSlot")
            .field(&self.0.is_some())
            .finish()
    }
}

/// Core IME engine managing layered `mmap` lexicons, `SQLite` WAL user store, Stage-2 worker, and
/// LRU sessions.
#[derive(Debug)]
pub struct ChimeEngine {
    app_support_dir: Option<PathBuf>,
    bundle_resources_dir: Option<PathBuf>,
    config: ChimeConfig,
    lexicon: Lexicon,
    user_store: UserStore,
    decoder: LatticeDecoder,
    #[cfg(feature = "neural-mlx")]
    async_reranker: Option<AsyncRerankHandle>,
    #[cfg(feature = "neural-mlx")]
    async_wake_cb: AsyncWakeSlot,
    installed_packs_count: usize,
    installed_packs_meta: Vec<InstalledPackSummary>,
    inline_english_mode: bool,
    sessions: VecDeque<InputSession>,
    next_session_id: u64,
    /// RAM-only cross-window entity hot-memory `(entity, last_committed_at)` (max 64 entries,
    /// 30-min TTL, zero disk persistence).
    recent_entities: VecDeque<(String, Instant)>,
    /// RAM-only live screen/window/clipboard context entities shared across Keyboard (Stage-1 +
    /// Route A) and Voice (`PhoneticRAG` + Pass 1). Strictly 10-min TTL, max 64 entries, sanitized
    /// against secrets/PII, zero disk writes.
    live_context_entities: VecDeque<LiveContextEntity>,
    /// RAM-only per-app verified rolling committed context `(app_bundle_id -> (tail_text,
    /// last_commit_at))` (20-min TTL, block-sliding 1,200-char cap) used as fallback whenever
    /// macOS AX returns empty `left_context` (terminals, Electron, canvas apps).
    app_rolling_context: HashMap<String, (String, Instant)>,
    /// RAM-only per-app unified cross-modal (keyboard + voice) block-sliding discourse history
    /// `(app_bundle_id -> (history_text, last_commit_at))` (20-min TTL, append-only up to 1,200
    /// chars then compacted to ~600 chars on a `\n` turn boundary for GPU KV Prefix Cache reuse).
    /// Consumed exclusively by Pass 2 `[HISTORY]` (`v13+`); NEVER fed into Pass 1 acoustics.
    app_discourse_history: HashMap<String, (String, Instant)>,
    /// Strongly-typed tuning hyperparameters (loadable from TOML via `CHIME_TUNING_CONFIG` or
    /// [`ChimeEngine::set_tuning_config`], `clade:RFC-64` M5.2).
    tuning: TuningConfig,
    /// Lock-free runtime diagnostic counters (`clade:RFC-64` M0.7).
    counters: RuntimeCounters,
}

impl Default for ChimeEngine {
    fn default() -> Self {
        Self::new(ChimeConfig::default())
    }
}

impl ChimeEngine {
    /// Initializes an in-memory engine with built-in seed vocabulary (ideal for unit tests &
    /// stateless CLI).
    #[must_use]
    pub fn new(config: ChimeConfig) -> Self {
        Self {
            app_support_dir: None,
            bundle_resources_dir: None,
            config,
            lexicon: Lexicon::with_builtin_seed(),
            user_store: UserStore::new(),
            decoder: LatticeDecoder::new(),
            #[cfg(feature = "neural-mlx")]
            async_reranker: None,
            #[cfg(feature = "neural-mlx")]
            async_wake_cb: AsyncWakeSlot::default(),
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            recent_entities: VecDeque::with_capacity(64),
            live_context_entities: VecDeque::with_capacity(64),
            app_rolling_context: HashMap::new(),
            app_discourse_history: HashMap::new(),
            tuning: TuningConfig::load_from_env(),
            counters: RuntimeCounters::default(),
        }
    }

    /// Initializes an engine with pre-mounted [`Lexicon`], [`UserStore`], and optional MLX GPU
    /// worker (used by engine-level timing benchmarks and integration tests).
    #[cfg(feature = "neural-mlx")]
    #[must_use]
    pub fn with_custom_assets(
        config: ChimeConfig,
        lexicon: Lexicon,
        user_store: UserStore,
        async_reranker: Option<AsyncRerankHandle>,
        tuning: TuningConfig,
    ) -> Self {
        if let Some(worker) = async_reranker.as_ref() {
            worker.set_search_config(tuning.beam, tuning.channel);
        }
        Self {
            app_support_dir: None,
            bundle_resources_dir: None,
            config,
            lexicon,
            user_store,
            decoder: LatticeDecoder::new(),
            async_reranker,
            async_wake_cb: AsyncWakeSlot::default(),
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            recent_entities: VecDeque::with_capacity(64),
            live_context_entities: VecDeque::with_capacity(64),
            app_rolling_context: HashMap::new(),
            app_discourse_history: HashMap::new(),
            tuning,
            counters: RuntimeCounters::default(),
        }
    }

    /// Returns the active [`TuningConfig`].
    #[must_use]
    pub const fn tuning_config(&self) -> TuningConfig {
        self.tuning
    }

    /// Registers a push-notification callback fired by the background Metal GPU worker immediately
    /// after emitting an async Route-A, rerank, or ghost result (`clade:RFC-64` M4.2).
    #[cfg(feature = "neural-mlx")]
    pub fn set_async_wake_callback(&mut self, cb: Option<AsyncWakeCallback>) {
        self.async_wake_cb.0.clone_from(&cb);
        if let Some(worker) = self.async_reranker.as_ref() {
            worker.set_wake_callback(cb);
        }
    }

    /// Replaces the active [`TuningConfig`] and pushes updated beam/channel parameters to the
    /// background MLX worker when attached.
    pub fn set_tuning_config(&mut self, tuning: TuningConfig) {
        self.tuning = tuning;
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = self.async_reranker.as_ref() {
            worker.set_search_config(tuning.beam, tuning.channel);
        }
    }

    /// Returns a point-in-time snapshot of [`RuntimeCountersSnapshot`].
    #[must_use]
    pub fn runtime_counters(&self) -> RuntimeCountersSnapshot {
        #[cfg(feature = "neural-mlx")]
        let tier2_changed = self
            .async_reranker
            .as_ref()
            .map_or(0, AsyncRerankHandle::tier2_changed_top1_count);
        #[cfg(not(feature = "neural-mlx"))]
        let tier2_changed = 0;
        self.counters.snapshot(tier2_changed)
    }

    /// Resets all runtime diagnostic counters (including the worker's Tier-2 counter).
    pub fn reset_runtime_counters(&self) {
        self.counters.reset();
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = self.async_reranker.as_ref() {
            worker.reset_tier2_counters();
        }
    }

    /// Initializes a full production engine backed by `app_support_dir` (`config.toml`,
    /// `user_store.db`, `dicts/*.imedict`, `packs/*.imepack`, `neural/`) and optional
    /// `bundle_resources_dir/core.imedict`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if creating `app_support_dir` fails. Individual corrupt optional
    /// assets degrade gracefully without crashing the IME.
    pub fn with_data_dir(
        app_support_dir: &Path,
        bundle_resources_dir: Option<&Path>,
    ) -> Result<Self, EngineError> {
        std::fs::create_dir_all(app_support_dir)?;
        std::fs::create_dir_all(app_support_dir.join("dicts"))?;
        std::fs::create_dir_all(app_support_dir.join("packs"))?;

        let config =
            ChimeConfig::load_or_init(&app_support_dir.join("config.toml")).unwrap_or_default();
        let user_store =
            UserStore::open_sqlite(&app_support_dir.join("user_store.db")).unwrap_or_default();

        let mut engine = Self {
            app_support_dir: Some(app_support_dir.to_path_buf()),
            bundle_resources_dir: bundle_resources_dir.map(Path::to_path_buf),
            config,
            lexicon: Lexicon::with_builtin_seed(),
            user_store,
            decoder: LatticeDecoder::new(),
            #[cfg(feature = "neural-mlx")]
            async_reranker: None,
            #[cfg(feature = "neural-mlx")]
            async_wake_cb: AsyncWakeSlot::default(),
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            recent_entities: VecDeque::with_capacity(64),
            live_context_entities: VecDeque::with_capacity(64),
            app_rolling_context: HashMap::new(),
            app_discourse_history: HashMap::new(),
            tuning: TuningConfig::load_from_env(),
            counters: RuntimeCounters::default(),
        };
        engine.reload_assets();
        Ok(engine)
    }

    /// Hot-reloads `config.toml`, mounted `.imedict` dictionaries, `.imepack` cartridges,
    /// `macOS` text replacements, and Stage-2 neural model + `Multi-LoRA` sidecar adapters!
    #[allow(clippy::too_many_lines)]
    pub fn reload_assets(&mut self) {
        if let Some(dir) = &self.app_support_dir
            && let Ok(cfg) = ChimeConfig::load_or_init(&dir.join("config.toml"))
        {
            self.config = cfg;
        }

        let core_dict_path = self
            .bundle_resources_dir
            .as_ref()
            .map(|r| r.join("core.imedict"))
            .filter(|p| p.exists());
        let mut lex = if core_dict_path.is_some() {
            Lexicon::with_core_grammar()
        } else {
            Lexicon::with_builtin_seed()
        };
        if let Some(core_path) = core_dict_path {
            let _ = lex.mount_compiled_mmap(&core_path);
        }
        #[cfg(feature = "neural-mlx")]
        let mut lora_specs: Vec<LoraMountSpec> = Vec::new();
        self.installed_packs_count = 0;
        self.installed_packs_meta.clear();

        if let Some(dir) = &self.app_support_dir {
            let dicts_dir = dir.join("dicts");
            if let Ok(entries) = std::fs::read_dir(&dicts_dir) {
                let mut paths: Vec<PathBuf> = entries
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("imedict"))
                    .collect();
                paths.sort();
                for path in paths {
                    let _ = lex.mount_compiled_mmap(&path);
                }
            }

            let packs = discover_installed_packs(dir);
            self.installed_packs_count = packs.len();
            for pack in packs {
                let eff_id = pack.manifest.effective_id();
                self.installed_packs_meta.push(InstalledPackSummary {
                    id: eff_id.clone(),
                    name: pack.manifest.name.clone(),
                    version: pack.manifest.version.clone(),
                    has_lora: pack.lora_path.is_some(),
                });
                if let Some(dp) = pack.dict_path {
                    let _ = lex.mount_compiled_mmap(&dp);
                }
                #[cfg(feature = "neural-mlx")]
                if let Some(lp) = pack.lora_path {
                    lora_specs.push(LoraMountSpec {
                        id: eff_id,
                        path: lp,
                        scale: pack.manifest.lora_scale,
                        routing: pack.manifest.routing,
                    });
                }
            }

            // Opportunistically import macOS System Text Replacements if readable.
            if let Some(home) = std::env::var_os("HOME") {
                let tr_db =
                    PathBuf::from(home).join("Library/KeyboardServices/TextReplacements.db");
                if tr_db.exists() {
                    let _ = import_macos_text_replacements(&tr_db, &mut lex);
                }
            }

            #[cfg(feature = "neural-mlx")]
            {
                let user_neural_dir = dir.join("neural");
                let bundle_neural_dir =
                    self.bundle_resources_dir.as_ref().map(|r| r.join("neural"));
                let chosen_neural = if user_neural_dir.join("model.safetensors").exists() {
                    Some(user_neural_dir)
                } else {
                    bundle_neural_dir.filter(|b| b.join("model.safetensors").exists())
                };
                // Drop the previous Metal GPU worker BEFORE loading the replacement so peak RSS
                // during asset hot-reload never holds two resident model copies (`clade:RFC-64`
                // M4.5).
                self.decoder.set_reranker(None);
                self.async_reranker = None;
                if let Some(n_dir) = chosen_neural
                    && let Ok(worker) =
                        AsyncRerankHandle::spawn_from_dir_with_loras(&n_dir, lora_specs)
                {
                    worker.set_search_config(self.tuning.beam, self.tuning.channel);
                    worker.set_wake_callback(self.async_wake_cb.0.clone());
                    // When Route A constrained autoregressive beam decoding is available, Stage-1
                    // stays 100% pure CPU (<0.3ms) instead of firing a redundant synchronous
                    // 12-layer midpoint MLX forward pass right before Route A!
                    if worker.has_constrained_decoder() {
                        self.decoder.set_reranker(None);
                    } else {
                        self.decoder
                            .set_reranker(Some(Box::new(MidpointPrefixAdapter {
                                worker: worker.clone(),
                            })));
                    }
                    self.async_reranker = Some(worker);
                    self.sync_tier2_worker();
                }
            }
            #[cfg(not(feature = "neural-mlx"))]
            {
                self.decoder.set_reranker(None);
            }
        }
        self.lexicon = lex;
    }

    fn resolve_tier2_dir(&self, cfg: &ChimeConfig) -> Option<PathBuf> {
        let configured = cfg.tier2_model_dir.trim();
        let candidate = if configured.is_empty() {
            self.app_support_dir
                .as_ref()
                .map(|d| d.join("models/tier2"))
        } else if let Some(rest) = configured.strip_prefix("~/") {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .map(|h| h.join(rest))
        } else {
            Some(PathBuf::from(configured))
        }?;
        if candidate.join("config.json").is_file()
            && candidate.join("vocab.json").is_file()
            && candidate.join("merges.txt").is_file()
        {
            Some(candidate)
        } else {
            None
        }
    }

    #[cfg(feature = "neural-mlx")]
    fn sync_tier2_worker(&self) {
        let Some(worker) = &self.async_reranker else {
            return;
        };
        let t2_cfg = Tier2Config {
            margin_threshold: self.config.tier2_margin_threshold,
            alpha: self.config.tier2_alpha,
            ..Tier2Config::default()
        };
        let target_dir = if self.config.tier2_enabled {
            self.resolve_tier2_dir(&self.config)
        } else {
            None
        };
        worker.configure_tier2_async(target_dir.as_deref(), t2_cfg);
    }

    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    const fn sync_tier2_worker(&self) {}

    /// Updates the runtime configuration and persists it if `app_support_dir` is configured.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Config`] if saving `config.toml` fails.
    pub fn update_config(&mut self, config: ChimeConfig) -> Result<(), EngineError> {
        let tier2_changed = self.config.tier2_enabled != config.tier2_enabled
            || self.config.tier2_model_dir != config.tier2_model_dir
            || (self.config.tier2_margin_threshold - config.tier2_margin_threshold).abs() > 1e-4
            || (self.config.tier2_alpha - config.tier2_alpha).abs() > 1e-4;
        if let Some(dir) = &self.app_support_dir {
            config.save(&dir.join("config.toml"))?;
        }
        self.config = config;
        if tier2_changed {
            self.sync_tier2_worker();
        }
        Ok(())
    }

    /// Borrows the current [`ChimeConfig`].
    #[must_use]
    pub const fn config(&self) -> &ChimeConfig {
        &self.config
    }

    /// Returns a live status snapshot for UI diagnostics.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let detected_t2 = self
            .resolve_tier2_dir(&self.config)
            .map_or_default(|p| p.display().to_string());
        #[cfg(feature = "neural-mlx")]
        let (neural_loaded, tier2_loaded, active_loras) = (
            self.async_reranker.is_some(),
            self.async_reranker
                .as_ref()
                .is_some_and(AsyncRerankHandle::has_tier2),
            self.async_reranker
                .as_ref()
                .map_or(0, AsyncRerankHandle::lora_count),
        );
        #[cfg(not(feature = "neural-mlx"))]
        let (neural_loaded, tier2_loaded, active_loras) = (false, false, 0);

        EngineStatus {
            scheme: self.config.scheme,
            pinyin_keys: self.lexicon.pinyin_key_count(),
            word_entries: self.lexicon.total_word_entries(),
            learned_habits: self.user_store.habit_count(),
            neural_loaded,
            tier2_loaded,
            tier2_model_dir: detected_t2,
            installed_packs: self.installed_packs_count,
            active_loras,
            pack_details: self.installed_packs_meta.clone(),
        }
    }

    /// Flushes transient caches, shrinks inactive session buffers, and trims `SQLite` page caches
    /// in response to OS memory pressure (essential for iOS keyboard extension Jetsam headroom).
    pub fn handle_memory_warning(&mut self) {
        while self.sessions.len() > 2 {
            self.sessions.pop_front();
        }
        for sess in &mut self.sessions {
            sess.decode_cache.clear();
            if !sess.is_composing() {
                sess.all_candidates.clear();
                sess.all_candidates.shrink_to_fit();
                sess.touch_hints.clear();
                sess.touch_hints.shrink_to_fit();
            }
            sess.en_suppressed_words.clear();
            sess.en_suppressed_words.shrink_to_fit();
        }
        self.recent_entities.clear();
        self.recent_entities.shrink_to_fit();
        self.live_context_entities.clear();
        self.live_context_entities.shrink_to_fit();
        self.app_rolling_context.clear();
        self.app_rolling_context.shrink_to_fit();
        self.app_discourse_history.clear();
        self.app_discourse_history.shrink_to_fit();
        self.user_store.trim_memory();
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.trim_memory();
        }
    }

    /// Removes an installed `.imepack` cartridge directory by slug (`packs/<slug>.imepack`) and
    /// hot-reloads active lexicons and `LoRA` adapters.
    pub fn remove_installed_pack(&mut self, pack_id: &str) -> bool {
        let slug = pack_id.trim();
        if slug.is_empty()
            || !slug
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return false;
        }
        let Some(dir) = &self.app_support_dir else {
            return false;
        };
        let target = dir.join("packs").join(format!("{slug}.imepack"));
        if !target.exists() {
            return false;
        }
        if std::fs::remove_dir_all(&target).is_ok() {
            self.reload_assets();
            true
        } else {
            false
        }
    }

    /// Imports a user-selected file (`.scel`, `.bdict`, `.dict.yaml`, `.tsv`, `.imedict`,
    /// `.imepack` dir, or `.imepack.zip` archive), compiles/extracts it into `app_support_dir`, and
    /// hot-mounts immediately!
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if parsing or writing the imported asset fails.
    pub fn import_external_asset(&mut self, path: &Path) -> Result<usize, EngineError> {
        let support_dir = self
            .app_support_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let dicts_dir = support_dir.join("dicts");
        std::fs::create_dir_all(&dicts_dir)?;

        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if (path.is_dir() && path.join("manifest.json").exists()) || ext == "zip" {
            let manifest = install_imepack_dir(path, &support_dir)?;
            self.reload_assets();
            return Ok(usize::from(manifest.has_dictionary)
                + usize::from(manifest.has_lora)
                + usize::from(manifest.has_safetensors));
        }
        if ext == "imedict" {
            let stem = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("custom.imedict");
            let dst = dicts_dir.join(stem);
            if path != dst {
                std::fs::copy(path, &dst)?;
            }
            self.lexicon.mount_compiled_mmap(&dst)?;
            return Ok(1);
        }

        let mut imported_lex = Lexicon::new();
        let stats = if ext == "scel" {
            parse_scel_bytes(&std::fs::read(path)?, &mut imported_lex)?
        } else if ext == "bdict" {
            parse_bdict_bytes(&std::fs::read(path)?, &mut imported_lex)?
        } else {
            let text = std::fs::read_to_string(path)?;
            if path.to_string_lossy().ends_with(".dict.yaml") {
                parse_rime_dict_yaml(&text, &mut imported_lex)
            } else {
                parse_tsv_dict(&text, &mut imported_lex)
            }
        };

        if stats.imported_entries > 0 {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("imported")
                .trim_end_matches(".dict");
            let out_path = dicts_dir.join(format!("{stem}.imedict"));
            let builder = CompiledDictBuilder::from_lexicon(&imported_lex);
            builder.write_to_file(&out_path)?;
            self.lexicon.mount_compiled_mmap(&out_path)?;
        }
        Ok(stats.imported_entries)
    }

    /// Borrows the underlying [`Lexicon`] mutably.
    pub fn lexicon_mut(&mut self) -> &mut Lexicon {
        &mut self.lexicon
    }

    /// Borrows the underlying [`Lexicon`].
    #[must_use]
    pub const fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    /// Borrows the underlying [`UserStore`].
    #[must_use]
    pub const fn user_store(&self) -> &UserStore {
        &self.user_store
    }

    /// Clears all learned personal word habits and negative feedback overrides from RAM and
    /// `SQLite`.
    pub fn clear_user_habits(&mut self) {
        self.user_store.clear_all();
    }

    /// Exports a portable, privacy-safe `.chimesync` snapshot of personal word habits, bigrams,
    /// app affinities, and negative overrides.
    #[must_use]
    pub fn export_user_sync_snapshot(&self) -> chime_lexicon::UserSyncSnapshot {
        self.user_store.export_sync_snapshot()
    }

    /// Performs an idempotent incremental merge of a `.chimesync` snapshot into both RAM and
    /// `SQLite` WAL storage.
    ///
    /// # Errors
    ///
    /// Returns an error message string if the `SQLite` merge transaction fails.
    pub fn import_user_sync_snapshot(
        &mut self,
        snapshot: chime_lexicon::UserSyncSnapshot,
    ) -> Result<chime_lexicon::UserSyncImportReport, String> {
        self.user_store
            .import_sync_snapshot(snapshot)
            .map_err(|e| e.to_string())
    }

    /// Reloads personal language habits from `SQLite` (used on iOS when `Chime.app` imports a
    /// `.chimesync` snapshot into the shared App Group DB while `ChimeKeyboard.appex` is live).
    ///
    /// # Errors
    ///
    /// Returns an error message string if reloading from `SQLite` fails.
    pub fn reload_user_habits(&mut self) -> Result<(), String> {
        self.user_store.reload_from_db().map_err(|e| e.to_string())
    }

    /// Allocates a lightweight `session_id`, evicting the oldest session if over
    /// `MAX_ACTIVE_SESSIONS`.
    pub fn create_session(&mut self, app_bundle_id: impl Into<String>) -> u64 {
        let id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        if self.sessions.len() >= MAX_ACTIVE_SESSIONS {
            self.sessions.pop_front();
        }
        let mut sess = InputSession::new(id, app_bundle_id.into());
        sess.inline_english_mode = self.inline_english_mode;
        self.sessions.push_back(sess);
        id
    }

    /// Destroys a session when `deactivateServer` fires on `macOS`.
    pub fn destroy_session(&mut self, session_id: u64) {
        self.sessions.retain(|s| s.id != session_id);
    }

    /// Resets any active preedit buffer in `session_id`.
    pub fn reset_session(&mut self, session_id: u64) {
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.cancel_in_flight_route_a();
        }
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            sess.clear_composing();
            sess.clear_en_tracking();
            sess.ghost_suggestion = None;
        }
    }

    /// Handles `IMKInputController.commitComposition(_:)`: clears active preedit ONLY when
    /// composing, preserving any post-commit `ghost_suggestion` (`⇥ 联想`) so `一路 Tab` works!
    pub fn commit_composition_if_active(&mut self, session_id: u64) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if self.sessions[idx].is_composing() {
            self.sessions[idx].clear_composing();
        }
        self.build_snapshot(idx, false, String::new())
    }

    /// Synchronizes the session's sliding context window (`left_context`, up to 128 chars) with
    /// real surrounding document text observed via `IMKTextInput.attributedSubstring` when idle.
    /// Passing an empty string explicitly clears stale `left_context` (e.g., cursor at start of
    /// field/line or after `Cmd+A/V/X/Z`) so Pangu auto-spacing never fires against stale CJK.
    pub fn sync_surrounding_context(&mut self, session_id: u64, surrounding_left: &str) {
        self.sync_surrounding_context_with_right(session_id, surrounding_left, "");
    }

    /// Extended surrounding-context sync that also captures up to 32 characters immediately after
    /// the cursor (`surrounding_right`, `clade:RFC-64` M2.6) so mid-line insertion switches Route A
    /// to [`ScoringMode::OpenContextual`].
    pub fn sync_surrounding_context_with_right(
        &mut self,
        session_id: u64,
        surrounding_left: &str,
        surrounding_right: &str,
    ) {
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == session_id)
            .map_or_default(|s| s.app_bundle_id.clone());
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id)
            && !sess.is_composing()
        {
            if surrounding_left.is_empty() {
                sess.left_context.clear();
                sess.last_committed_char = None;
                sess.clear_en_tracking();
            } else {
                let chars: Vec<char> = surrounding_left.chars().collect();
                let start = chars.len().saturating_sub(128);
                sess.left_context = chars[start..].iter().collect();
                sess.last_committed_char = sess.left_context.chars().last();
            }
            if surrounding_right.is_empty() {
                sess.right_context.clear();
            } else {
                sess.right_context = surrounding_right.chars().take(32).collect();
            }
        }
        if !surrounding_left.is_empty() {
            let _ = self.ingest_live_context_text_for_app(surrounding_left, &app_id);
        }
    }

    /// Ingests sanitized, RAM-only entities from live macOS screen context (active window title,
    /// focused document text, or newly updated non-secret clipboard snippet) into the shared
    /// cross-modal entity bus feeding BOTH Keyboard (Stage-1 + Route A) and Voice (`PhoneticRAG`).
    /// Automatically scopes passive captures to the currently active session's app bundle ID so
    /// stale prose from one app never hijacks Pass 1 acoustics in another app.
    pub fn ingest_live_context_text(&mut self, raw_text: &str) -> usize {
        let active_app_id = self
            .sessions
            .back()
            .map_or_default(|s| s.app_bundle_id.clone());
        self.ingest_live_context_text_for_app(raw_text, &active_app_id)
    }

    /// App-scoped variant of [`Self::ingest_live_context_text`].
    pub fn ingest_live_context_text_for_app(
        &mut self,
        raw_text: &str,
        app_bundle_id: &str,
    ) -> usize {
        let trimmed = raw_text.trim();
        if trimmed.is_empty() || sanitize::is_sensitive_or_secret_text(trimmed) {
            return 0;
        }
        let extracted = voice_bridge::extract_surrounding_entities(&self.lexicon, trimmed, 20);
        let mut count = 0usize;
        for surface in extracted {
            if self.promote_live_entity_scoped(&surface, app_bundle_id, false) {
                count += 1;
            }
        }
        count
    }

    /// Clears all RAM-only live screen/clipboard entities immediately.
    pub fn clear_live_context(&mut self) {
        self.live_context_entities.clear();
    }

    /// Returns currently active (within 10-min TTL) live screen/clipboard & 1-correction entities
    /// across all apps, newest first (used by Keyboard Stage-1/Route A and Pass 2 Phonetic RAG).
    #[must_use]
    pub fn active_live_entities(&self) -> Vec<String> {
        let now = Instant::now();
        self.live_context_entities
            .iter()
            .rev()
            .filter(|e| now.saturating_duration_since(e.last_seen) < Duration::from_mins(10))
            .map(|e| e.surface.clone())
            .collect()
    }

    /// Returns live entities scoped to `app_bundle_id` plus explicit cross-app user corrections
    /// (`app_bundle_id.is_empty()`), newest first. Used for Pass 1's unconditional pre-speech
    /// acoustic prompt so passive text captured in another app (e.g. a browser chat) never
    /// degrades acoustics in the current app (e.g. a terminal or IDE).
    #[must_use]
    pub(crate) fn active_live_entities_for_app(&self, app_bundle_id: &str) -> Vec<String> {
        let now = Instant::now();
        self.live_context_entities
            .iter()
            .rev()
            .filter(|e| {
                now.saturating_duration_since(e.last_seen) < Duration::from_mins(10)
                    && (e.app_bundle_id.is_empty()
                        || (!app_bundle_id.is_empty() && e.app_bundle_id == app_bundle_id))
            })
            .map(|e| e.surface.clone())
            .collect()
    }

    /// Promotes an explicit user correction or verified entity globally across apps (`app_bundle_id
    /// = ""`).
    pub(crate) fn promote_live_entity(&mut self, surface: &str) -> bool {
        self.promote_live_entity_scoped(surface, "", true)
    }

    pub(crate) fn promote_live_entity_scoped(
        &mut self,
        surface: &str,
        app_bundle_id: &str,
        is_explicit_correction: bool,
    ) -> bool {
        let trimmed = surface.trim();
        if trimmed.is_empty() || sanitize::is_sensitive_or_secret_text(trimmed) {
            return false;
        }
        // Passive screen/AX captures must pass strict information-theoretic entropy gating so
        // everyday conversational phrases never poison the cross-modal entity bus.
        if !is_explicit_correction
            && !voice_bridge::is_high_information_entity(&self.lexicon, trimmed)
        {
            return false;
        }
        let is_ascii = trimmed.is_ascii();
        let compact_key = if is_ascii {
            let key: String = trimmed
                .bytes()
                .filter(u8::is_ascii_alphabetic)
                .map(|b| char::from(b.to_ascii_lowercase()))
                .collect();
            if key.len() < 2 || key.len() > 28 {
                return false;
            }
            key
        } else {
            let char_cnt = trimmed.chars().count();
            if !(2..=6).contains(&char_cnt) {
                return false;
            }
            let overrides: HashMap<&str, &str> = HashMap::new();
            let Some(py_spaced) = chime_lexicon::annotate_chinese_word(trimmed, &overrides) else {
                return false;
            };
            let key: String = py_spaced.chars().filter(|c| !c.is_whitespace()).collect();
            if key.len() < 4 {
                return false;
            }
            key
        };

        let now = Instant::now();
        let mut upgraded_global = app_bundle_id.is_empty();
        self.live_context_entities.retain(|e| {
            let fresh = now.saturating_duration_since(e.last_seen) < Duration::from_mins(10);
            let same = if e.is_ascii && is_ascii {
                e.compact_key == compact_key
            } else {
                e.surface == trimmed
            };
            if fresh && same && e.app_bundle_id.is_empty() {
                upgraded_global = true;
            }
            fresh && !same
        });
        if self.live_context_entities.len() >= 64 {
            self.live_context_entities.pop_front();
        }
        self.live_context_entities.push_back(LiveContextEntity {
            surface: trimmed.to_string(),
            compact_key,
            is_ascii,
            app_bundle_id: if upgraded_global {
                String::new()
            } else {
                app_bundle_id.to_string()
            },
            last_seen: now,
        });
        true
    }

    /// Toggles Chinese full-width (`。，`) vs ASCII (`.,`) punctuation, persisting to
    /// `config.toml`.
    pub fn toggle_punctuation(&mut self, session_id: u64) -> EngineResponse {
        self.config.chinese_punctuation = !self.config.chinese_punctuation;
        if let Some(dir) = &self.app_support_dir {
            let _ = self.config.save(&dir.join("config.toml"));
        }
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse {
                handled: true,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles automatic half-width Pangu spacing around English & numbers, persisting to
    /// `config.toml`.
    pub fn toggle_pangu_spacing(&mut self, session_id: u64) -> EngineResponse {
        self.config.pangu_spacing = !self.config.pangu_spacing;
        if let Some(dir) = &self.app_support_dir {
            let _ = self.config.save(&dir.join("config.toml"));
        }
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse {
                handled: true,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles the Doubao-style `5x5` expanded candidate grid (`grid_expanded`).
    pub fn toggle_grid_expanded(&mut self, session_id: u64) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].all_candidates.is_empty() {
            self.sessions[idx].grid_expanded = !self.sessions[idx].grid_expanded;
        }
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles inline English mode on a clean modifier tap (or commits raw ASCII while staying in
    /// Chinese mode when `shift_commit_mode == CommitKeepChinese` during active preedit).
    pub fn toggle_inline_english(&mut self, session_id: u64) -> EngineResponse {
        let pangu = self.config.pangu_spacing;
        let shift_mode = self.config.shift_commit_mode;
        let Some(idx) = self.touch_session(session_id) else {
            self.inline_english_mode = !self.inline_english_mode;
            for s in &mut self.sessions {
                s.inline_english_mode = self.inline_english_mode;
            }
            return EngineResponse {
                handled: true,
                inline_english_mode: self.inline_english_mode,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        let was_composing = self.sessions[idx].is_composing();
        if !(was_composing && shift_mode == ShiftCommitMode::CommitKeepChinese) {
            self.inline_english_mode = !self.inline_english_mode;
            for s in &mut self.sessions {
                s.inline_english_mode = self.inline_english_mode;
            }
        }
        let sess = &mut self.sessions[idx];
        sess.ghost_suggestion = None;
        sess.clear_en_tracking();
        let mut raw_commit = std::mem::take(&mut sess.partial_prefix);
        raw_commit.push_str(&std::mem::take(&mut sess.raw_buffer));
        sess.clear_composing();
        let committed = apply_boundary_pangu_spacing(&sess.left_context, &raw_commit, pangu);
        if !committed.is_empty() {
            sess.record_emitted_text(&committed);
        }
        let gen_id = sess.generation_id;
        EngineResponse {
            handled: true,
            committed_text: committed,
            inline_english_mode: self.inline_english_mode,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast
                && !(was_composing && shift_mode == ShiftCommitMode::CommitKeepChinese),
            generation_id: gen_id,
            ..EngineResponse::default()
        }
    }

    /// Returns `true` while an asynchronous Route A neural beam decode is still in flight for
    /// `session_id`'s current keystroke generation.
    #[cfg(not(feature = "neural-mlx"))]
    #[must_use]
    #[allow(clippy::unused_self)]
    pub const fn is_route_a_pending(&self, _session_id: u64) -> bool {
        false
    }

    /// Returns `true` when `session_id` has an in-flight asynchronous Route A or Phase-2 Tier-2
    /// decode for its current `generation_id` that macOS polling should keep awaiting
    /// (`clade:RFC-64` M1.3).
    #[must_use]
    pub fn has_pending_async_work(&self, session_id: u64) -> bool {
        #[cfg(feature = "neural-mlx")]
        {
            self.sessions.iter().any(|s| {
                s.id == session_id
                    && !s.user_touched_candidates
                    && (s.pending_route_a_gen == Some(s.generation_id)
                        || s.pending_tier2_gen == Some(s.generation_id))
            })
        }
        #[cfg(not(feature = "neural-mlx"))]
        {
            let _ = session_id;
            false
        }
    }

    /// Polls completed asynchronous Stage-2 neural reranks and asynchronous Route A neural beam
    /// decodes, applying the Anti-Jitter Freeze Window before refreshing the candidate bar.
    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    pub const fn poll_async_rerank(&mut self, _session_id: u64) -> Option<EngineResponse> {
        None
    }

    /// Returns `true` while an asynchronous Route A neural beam decode is still in flight for
    /// `session_id`'s current keystroke generation.
    #[cfg(feature = "neural-mlx")]
    #[must_use]
    pub fn is_route_a_pending(&self, session_id: u64) -> bool {
        self.sessions
            .iter()
            .any(|s| s.id == session_id && s.pending_route_a_gen == Some(s.generation_id))
    }

    /// Polls completed asynchronous Stage-2 neural reranks and asynchronous Route A neural beam
    /// decodes, applying the Anti-Jitter Freeze Window before refreshing the candidate bar.
    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_lines)]
    pub fn poll_async_rerank(&mut self, session_id: u64) -> Option<EngineResponse> {
        let (results, route_a_results, ghost_results) = {
            let worker = self.async_reranker.as_ref()?;
            (
                worker.drain_results(),
                worker.drain_route_a_results(),
                worker.drain_ghost_results(),
            )
        };
        if results.is_empty() && route_a_results.is_empty() && ghost_results.is_empty() {
            return None;
        }

        let mut updated_for_target = false;
        let freeze_ms = self.config.anti_jitter_ms;
        for res in results {
            let Some(sess) = self.sessions.iter_mut().find(|s| s.id == res.session_id) else {
                continue;
            };
            // Drop stale reranks from earlier keystrokes, or freeze the entire bar once the user
            // has interacted with candidates, moved their cursor, picked a partial prefix, or
            // expanded the 5x5 grid (strict WYSIWYG lock!).
            if sess.generation_id != res.generation_id
                || sess.all_candidates.is_empty()
                || sess.selected_global_idx != 0
                || sess.grid_expanded
                || sess.user_touched_candidates
                || !sess.partial_prefix.is_empty()
            {
                continue;
            }
            let mut displayed = sess.all_candidates.clone();
            emoji::strip_emoji_candidates(&mut displayed);
            let mut rescored = displayed.clone();
            let best_non_comp = displayed
                .iter()
                .find(|c| {
                    c.consumed_bytes == sess.raw_buffer.len() && c.kind != MatchKind::Completion
                })
                .map_or(f32::NEG_INFINITY, |c| c.score);
            for (cand, bonus) in rescored
                .iter_mut()
                .filter(|c| {
                    c.consumed_bytes == sess.raw_buffer.len()
                        && c.kind != MatchKind::Completion
                        && c.score >= best_non_comp - 5.4
                })
                .take(10)
                .zip(res.bonus_scores)
            {
                cand.score += bonus;
            }
            let lead_full_count = rescored
                .iter()
                .take_while(|c| {
                    c.consumed_bytes == sess.raw_buffer.len()
                        && !(c.kind == MatchKind::CodeSwitch && c.text == sess.raw_buffer)
                })
                .count();
            let mut full_part = rescored[..lead_full_count].to_vec();
            let rest_part = rescored[lead_full_count..].to_vec();
            full_part.sort_by(|a, b| b.score.total_cmp(&a.score));
            full_part.extend(rest_part);

            sess.all_candidates =
                apply_anti_jitter_freeze_window(&displayed, full_part, res.elapsed_ms, freeze_ms);
            let is_dev = UserStore::is_developer_app(&sess.app_bundle_id);
            let raw_buf = sess.raw_buffer.clone();
            let now_dt_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            datetime::inject_date_time_candidates(
                &mut sess.all_candidates,
                &raw_buf,
                now_dt_secs,
                self.config.date_time_shortcuts,
            );
            emoji::inject_emoji_and_kaomoji(
                &mut sess.all_candidates,
                &raw_buf,
                emoji::EmojiSuggestionOptions {
                    emoji_enabled: self.config.emoji_suggestions,
                    kaomoji_enabled: self.config.kaomoji_suggestions,
                    suppress_in_ide: self.config.suppress_emoji_in_ide,
                    is_developer_app: is_dev,
                },
            );
            if res.session_id == session_id {
                updated_for_target = true;
            }
        }

        let now_epoch_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        for ra in route_a_results {
            let Some(pos) = self.sessions.iter().position(|s| s.id == ra.session_id) else {
                continue;
            };
            if self.sessions[pos].generation_id != ra.generation_id
                || self.sessions[pos].all_candidates.is_empty()
                || ra.candidates.is_empty()
                || self.sessions[pos].selected_global_idx != 0
                || self.sessions[pos].grid_expanded
                || self.sessions[pos].user_touched_candidates
                || !self.sessions[pos].partial_prefix.is_empty()
            {
                if ra.is_tier2 {
                    self.counters.inc_tier2_dropped_stale();
                    if self.sessions[pos].pending_tier2_gen == Some(ra.generation_id) {
                        self.sessions[pos].pending_tier2_gen = None;
                    }
                }
                if self.sessions[pos].pending_route_a_gen == Some(ra.generation_id) {
                    self.sessions[pos].pending_route_a_gen = None;
                }
                continue;
            }
            let app_bundle_id = self.sessions[pos].app_bundle_id.clone();
            let mut effective_left = self.sessions[pos].left_context.clone();
            effective_left.push_str(&self.sessions[pos].partial_prefix);
            let raw_clone = self.sessions[pos].raw_buffer.clone();
            let mut displayed = self.sessions[pos].all_candidates.clone();
            emoji::strip_emoji_candidates(&mut displayed);

            let merged = self.merge_route_a_candidates(
                &app_bundle_id,
                &effective_left,
                &raw_clone,
                now_epoch_secs,
                &displayed,
                ra.candidates,
            );
            let merged_top1 = merged.first().map(|c| c.text.clone());
            // Route A (`BI-12L` constrained neural beam) is the authoritative semantic decoder;
            // Stage-1 Frame-0 is only an instant 0.3 ms placeholder while Route A completes.
            self.sessions[pos].pending_route_a_gen = None;
            if ra.is_tier2 {
                self.sessions[pos].pending_tier2_gen = None;
            }
            let exempt_freeze = self.tuning.timing.exempt_uninteracted_freeze
                && !self.sessions[pos].user_touched_candidates;
            let final_cands = if exempt_freeze {
                self.counters.inc_freeze_exempted();
                merged
            } else {
                let route_a_freeze_ms = if displayed
                    .first()
                    .is_some_and(|c| c.kind == MatchKind::TypoCorrected)
                {
                    u64::MAX
                } else {
                    freeze_ms.max(self.tuning.timing.route_a_freeze_floor_ms)
                };
                apply_anti_jitter_freeze_window(
                    &displayed,
                    merged,
                    ra.elapsed_ms,
                    route_a_freeze_ms,
                )
            };
            let final_top1 = final_cands.first().map(|c| c.text.as_str());
            let top1_was_frozen = merged_top1.as_deref().is_some()
                && final_top1 != merged_top1.as_deref()
                && displayed.first().map(|c| c.text.as_str()) == final_top1;
            if top1_was_frozen {
                self.counters.inc_freeze_triggered();
                if ra.is_tier2 {
                    self.counters.inc_tier2_dropped_frozen();
                }
            } else if ra.is_tier2 {
                self.counters.inc_tier2_displayed();
            } else {
                self.counters.inc_route_a_delivered();
            }
            self.sessions[pos].all_candidates = final_cands;
            self.apply_emoji_suggestions(pos);
            if ra.session_id == session_id {
                updated_for_target = true;
            }
        }

        for ghost in ghost_results {
            let Some(pos) = self.sessions.iter().position(|s| s.id == ghost.session_id) else {
                continue;
            };
            let sess = &mut self.sessions[pos];
            if sess.generation_id != ghost.generation_id
                || sess.is_composing()
                || sess.ghost_dismissed
                || sess.ghost_suggestion.is_some()
            {
                continue;
            }
            sess.ghost_suggestion = Some(ghost.ghost_text);
            if ghost.session_id == session_id {
                updated_for_target = true;
            }
        }

        if updated_for_target {
            let pos = self.sessions.iter().position(|s| s.id == session_id)?;
            Some(self.build_snapshot(pos, true, String::new()))
        } else {
            None
        }
    }

    /// Re-decodes an active composing session using an external synchronous [`NeuralReranker`]
    /// (such as iOS `CoreMLMicroReranker` on Apple Neural Engine) to enable mid-sentence
    /// open-prefix beam guidance, full-sentence neural scoring, and conservative `{的, 地, 得}`
    /// grammatical particle polish on Top-1 (`RES-150 Wave 11c`).
    ///
    /// Returns `None` if `session_id` is missing, `generation_id` is stale, `raw_buffer` is empty,
    /// the user has already moved the highlight cursor or expanded the grid (PM-24 WYSIWYG lock),
    /// or `inline_english_mode` is active.
    pub fn rescore_session_with_external_reranker(
        &mut self,
        session_id: u64,
        generation_id: u64,
        reranker: &Arc<dyn NeuralReranker>,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        #[derive(Debug)]
        struct ArcRerankerAdapter(Arc<dyn NeuralReranker>);
        impl NeuralReranker for ArcRerankerAdapter {
            fn score_batch(
                &self,
                left_context: &str,
                app_bundle_id: &str,
                candidates: &[Candidate],
            ) -> Vec<f32> {
                self.0.score_batch(left_context, app_bundle_id, candidates)
            }

            fn score_open_prefix_batch(
                &self,
                left_context: &str,
                app_bundle_id: &str,
                candidates: &[Candidate],
            ) -> Vec<f32> {
                self.0
                    .score_open_prefix_batch(left_context, app_bundle_id, candidates)
            }

            fn score_contextual_open_batch(
                &self,
                left_context: &str,
                app_bundle_id: &str,
                candidates: &[Candidate],
            ) -> Vec<f32> {
                self.0
                    .score_contextual_open_batch(left_context, app_bundle_id, candidates)
            }
        }

        let idx = self.sessions.iter().position(|s| s.id == session_id)?;
        if self.inline_english_mode
            || self.sessions[idx].generation_id != generation_id
            || self.sessions[idx].raw_buffer.is_empty()
            || self.sessions[idx].all_candidates.is_empty()
            || self.sessions[idx].selected_global_idx != 0
            || self.sessions[idx].grid_expanded
        {
            return None;
        }

        let raw_clone = self.sessions[idx].raw_buffer.clone();
        let app_clone = self.sessions[idx].app_bundle_id.clone();
        let effective_left = self.effective_left_context(idx);
        let touch_hints_clone = self.sessions[idx].touch_hints.clone();
        let ctx = DecodeContext {
            left_context: &effective_left,
            app_bundle_id: &app_clone,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs,
            touch_hints: &touch_hints_clone,
        };

        let guided_decoder =
            LatticeDecoder::new().with_reranker(Box::new(ArcRerankerAdapter(Arc::clone(reranker))));
        let mut cands = guided_decoder.decode(&raw_clone, &self.lexicon, &self.user_store, &ctx);
        if cands.is_empty() {
            return None;
        }

        Self::polish_top_candidate_de_particles(
            &effective_left,
            &app_clone,
            reranker.as_ref(),
            &mut cands,
        );

        self.sessions[idx].all_candidates = cands;
        self.inject_live_entity_stage1_matches(idx, &raw_clone);
        self.sessions[idx].tab_completion =
            extract_tab_only_completion(&mut self.sessions[idx].all_candidates);
        self.apply_emoji_suggestions(idx);

        Some(self.build_snapshot(idx, true, String::new()))
    }

    /// Runs a single batched neural check over `{的, 地, 得}` grammatical particle swaps of the
    /// Top-1 candidate, promoting a swapped variant only when it beats the original by a strict
    /// hysteresis margin (`+0.12` scaled nats, preventing false flips).
    fn polish_top_candidate_de_particles(
        left_context: &str,
        app_bundle_id: &str,
        reranker: &dyn NeuralReranker,
        cands: &mut Vec<Candidate>,
    ) {
        const DE_PARTICLES: [char; 3] = ['的', '地', '得'];
        const HYSTERESIS_MARGIN: f32 = 0.12;
        const MAX_VARIANTS: usize = 5;

        let Some(top0) = cands.first() else {
            return;
        };
        if matches!(top0.kind, MatchKind::CodeSwitch | MatchKind::Completion) {
            return;
        }
        let orig_text = top0.text.clone();
        let chars: Vec<char> = orig_text.chars().collect();
        let mut variants: Vec<Candidate> = Vec::with_capacity(MAX_VARIANTS + 1);
        variants.push(top0.clone());

        'outer: for (pos, &ch) in chars.iter().enumerate() {
            if !DE_PARTICLES.contains(&ch) {
                continue;
            }
            for &alt in &DE_PARTICLES {
                if alt == ch {
                    continue;
                }
                let mut mutated = chars.clone();
                mutated[pos] = alt;
                let text: String = mutated.into_iter().collect();
                if variants.iter().all(|v| v.text != text) {
                    let mut cand = top0.clone();
                    cand.text = text;
                    variants.push(cand);
                    if variants.len() > MAX_VARIANTS {
                        break 'outer;
                    }
                }
            }
        }
        if variants.len() <= 1 {
            return;
        }

        let scores = reranker.score_batch(left_context, app_bundle_id, &variants);
        let Some(&base_score) = scores.first() else {
            return;
        };
        if !base_score.is_finite() {
            return;
        }
        let mut best_idx = 0usize;
        let mut best_score = base_score;
        for (i, &sc) in scores.iter().enumerate().skip(1) {
            if sc.is_finite() && sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        if best_idx > 0 && (best_score - base_score) >= HYSTERESIS_MARGIN {
            let mut winner = variants[best_idx].clone();
            let winner_text = winner.text.clone();
            // Place the winning variant at Top-1 WITHOUT overwriting/erasing the original Top-1
            // (so e.g. promoting `得` for `de` keeps `的` immediately accessible at Top-2!).
            winner.score = cands[0].score + (best_score - base_score);
            cands.retain(|c| c.text != winner_text);
            cands.insert(0, winner);
        }
    }

    /// Returns a 26-bit lowercase ASCII bitmask (`bit 0 = 'a' .. bit 25 = 'z'`) of keys that can
    /// validly continue the active session's trailing syllable (`DES-370 §1.1`).
    #[must_use]
    pub fn valid_next_pinyin_keys(&self, session_id: u64) -> u32 {
        let Some(sess) = self.sessions.iter().find(|s| s.id == session_id) else {
            return 0;
        };
        if sess.raw_buffer.is_empty() {
            return 0;
        }
        chime_decoder::valid_next_pinyin_keys(&sess.raw_buffer, self.config.scheme)
    }

    /// Processes a single key event synchronously on the hot path.
    pub fn process_key(
        &mut self,
        session_id: u64,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        self.process_key_with_touch_hint(session_id, event, TouchKeyHint::default(), now_epoch_secs)
    }

    /// Processes a single key event accompanied by a 2D touchscreen neighbor hint (`DES-359 §4.2`).
    #[allow(clippy::too_many_lines)]
    pub fn process_key_with_touch_hint(
        &mut self,
        session_id: u64,
        event: KeyEvent,
        touch_hint: TouchKeyHint,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        // Opportunistically drain any finished Stage-2 rerank before handling the new key!
        let _ = self.poll_async_rerank(session_id);

        if event.secure_input || event.has_command_or_ctrl {
            self.reset_session(session_id);
            return EngineResponse::default();
        }

        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };

        self.sessions[idx].inline_english_mode = self.inline_english_mode;
        if self.inline_english_mode {
            return self.handle_inline_english_key(idx, event, now_epoch_secs);
        }

        let ch = event.ascii_char;
        let is_composing = self.sessions[idx].is_composing();

        // Handle Copilot-style `一路 Tab` contextual ghost completion when idle (even if a comma
        // or space was typed right after the trigger clause, e.g. `月有悲欢离合，` -> `Tab` ->
        // `人有旦夕祸福`)!
        if !is_composing {
            match event.virtual_key() {
                VirtualKey::Tab if !event.shift && !self.sessions[idx].ghost_dismissed => {
                    let resolved_ghost = self.sessions[idx]
                        .ghost_suggestion
                        .take()
                        .or_else(|| self.compute_ghost_for_session(idx));
                    if let Some(ghost) = resolved_ghost {
                        let prev_w = self.sessions[idx].last_committed_word.clone();
                        if !prev_w.is_empty() {
                            self.user_store
                                .record_bigram(&prev_w, &ghost, now_epoch_secs);
                        }
                        self.sessions[idx].last_committed_word.clone_from(&ghost);
                        self.sessions[idx].record_emitted_text(&ghost);
                        self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
                        self.maybe_dispatch_neural_ghost(idx);
                        return self.build_snapshot(idx, true, ghost);
                    }
                    self.sessions[idx].ghost_suggestion = None;
                    self.sessions[idx].ghost_dismissed = false;
                }
                VirtualKey::Escape if self.sessions[idx].ghost_suggestion.is_some() => {
                    // Dismiss ghost suggestion on Escape without passing Esc to host app!
                    self.sessions[idx].ghost_suggestion = None;
                    self.sessions[idx].ghost_dismissed = true;
                    return self.build_snapshot(idx, true, String::new());
                }
                VirtualKey::Delete => {
                    // Idle Backspace: keep sliding `left_context` accurate in terminals AND
                    // automatically revert any just-auto-committed Top-1 phrase immediately
                    // deleted!
                    self.sessions[idx].left_context.pop();
                    self.sessions[idx].last_committed_char =
                        self.sessions[idx].left_context.chars().last();
                    if let Some((prev_keys, prev_surf)) =
                        self.sessions[idx].last_auto_committed.take()
                    {
                        self.user_store.revert_commit(&prev_keys, &prev_surf);
                    }
                    self.sessions[idx].ghost_suggestion = None;
                    return EngineResponse {
                        handled: false,
                        chinese_punctuation: self.config.chinese_punctuation,
                        candidate_layout: self.config.candidate_layout,
                        ..EngineResponse::default()
                    };
                }
                VirtualKey::Return => {
                    self.sessions[idx].record_emitted_text("\n");
                    let rolling_app = self.sessions[idx].app_bundle_id.clone();
                    self.record_app_rolling_context(&rolling_app, "\n");
                    self.sessions[idx].last_auto_committed = None;
                    self.sessions[idx].ghost_suggestion = None;
                }
                VirtualKey::Left
                | VirtualKey::Right
                | VirtualKey::Up
                | VirtualKey::Down
                | VirtualKey::PageUp
                | VirtualKey::PageDown
                | VirtualKey::Other(0x73 | 0x77) => {
                    // Cursor moved to an unknown document offset; clear cached `left_context` so
                    // stale trailing CJK never injects a stray Pangu space after
                    // English/whitespace.
                    self.sessions[idx].left_context.clear();
                    self.sessions[idx].last_committed_char = None;
                    self.sessions[idx].ghost_suggestion = None;
                    self.sessions[idx].ghost_dismissed = false;
                }
                _ => {
                    self.sessions[idx].ghost_suggestion = None;
                    self.sessions[idx].ghost_dismissed = false;
                }
            }
        }

        if is_composing
            && let Some(nav_resp) = self.handle_composing_control_key(idx, event, now_epoch_secs)
        {
            return nav_resp;
        }

        // Microsoft Shuangpin uses `;` as the `ing` final key when already composing or after an
        // initial!
        let is_ms_ing_semicolon = self.config.scheme == ShuangpinScheme::Microsoft
            && ch == b';'
            && !self.sessions[idx].raw_buffer.is_empty();

        let starts_composing = ch.is_ascii_alphabetic();
        let continues_composing = !self.sessions[idx].raw_buffer.is_empty()
            && (ch.is_ascii_alphanumeric()
                || is_ms_ing_semicolon
                || matches!(ch, b'\'' | b'_' | b'.' | b'-' | b'/'));

        if starts_composing || continues_composing {
            let c = char::from(ch);
            self.sessions[idx].raw_buffer.push(c);
            self.sessions[idx].touch_hints.push(touch_hint);
            self.sessions[idx].full_sentence_keys.push(c);
            return self.recompute_session(idx, now_epoch_secs);
        }

        // Smart Chinese full-width punctuation (auto-commits active candidate if composing!).
        if self.config.chinese_punctuation && ch != 0 {
            if is_composing && PunctuationState::triggers_preedit_commit(ch) {
                let pick = self.sessions[idx].selected_global_idx;
                let mut resp = self.commit_candidate_global(idx, pick, now_epoch_secs, true);
                // If partial commit left remaining chars, flush top-1 of remainder too.
                if !self.sessions[idx].raw_buffer.is_empty() {
                    let tail = self.commit_candidate_global(idx, 0, now_epoch_secs, false);
                    resp.committed_text.push_str(&tail.committed_text);
                }
                let prev_ch = self.sessions[idx].last_committed_char;
                if let Some(mapped) = self.sessions[idx].punctuation.map_punctuation(ch, prev_ch) {
                    resp.committed_text.push_str(mapped);
                    self.sessions[idx].record_emitted_text(mapped);
                    self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
                    resp.ghost_text = self.sessions[idx]
                        .ghost_suggestion
                        .clone()
                        .unwrap_or_default();
                }
                resp.preedit_text.clear();
                resp.candidates.clear();
                return resp;
            } else if !is_composing {
                let prev_ch = self.sessions[idx].last_committed_char;
                if let Some(mapped) = self.sessions[idx].punctuation.map_punctuation(ch, prev_ch) {
                    self.sessions[idx].record_emitted_text(mapped);
                    let next_ghost = self.compute_ghost_for_session(idx);
                    self.sessions[idx].ghost_suggestion.clone_from(&next_ghost);
                    return EngineResponse {
                        handled: true,
                        committed_text: mapped.to_string(),
                        chinese_punctuation: self.config.chinese_punctuation,
                        ghost_text: next_ghost.unwrap_or_default(),
                        candidate_layout: self.config.candidate_layout,
                        ..EngineResponse::default()
                    };
                }
            }
        }

        // Symmetric Pangu auto-spacing before standalone ASCII digits typed right after CJK Hanzi
        // (`我有` + `100` + `个` -> `我有 100 个` when `pangu_spacing == true`, `我有100个` when
        // false).
        if !is_composing
            && self.config.pangu_spacing
            && ch.is_ascii_digit()
            && self.sessions[idx]
                .left_context
                .chars()
                .last()
                .is_some_and(is_cjk_hanzi)
        {
            let spaced = format!(" {}", char::from(ch));
            self.sessions[idx].record_emitted_text(&spaced);
            return EngineResponse {
                handled: true,
                committed_text: spaced,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        }

        if !is_composing && (ch.is_ascii_graphic() || ch == b' ') {
            let s = char::from(ch).to_string();
            self.sessions[idx].record_emitted_text(&s);
        }

        EngineResponse {
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            ..EngineResponse::default()
        }
    }

    /// Selects candidate `page_relative_index` (`0..eff_page_size`) on the active page (e.g. mouse
    /// click).
    pub fn select_candidate(
        &mut self,
        session_id: u64,
        page_relative_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].is_composing()
            && let Some(ghost) = self.sessions[idx].ghost_suggestion.take()
        {
            self.sessions[idx].record_emitted_text(&ghost);
            self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
            self.maybe_dispatch_neural_ghost(idx);
            return self.build_snapshot(idx, true, ghost);
        }
        let page_size = self.effective_page_size(idx);
        let page_start = (self.sessions[idx].selected_global_idx / page_size) * page_size;
        let global_idx = page_start + page_relative_index;
        self.commit_candidate_global(idx, global_idx, now_epoch_secs, false)
    }

    /// Selects a candidate directly by its 0-based `global_index` across the entire candidate list
    /// (independent of desktop page offsets, for continuous touch-scrolling UIs on iOS).
    pub fn select_candidate_global(
        &mut self,
        session_id: u64,
        global_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].is_composing()
            && let Some(ghost) = self.sessions[idx].ghost_suggestion.take()
        {
            self.sessions[idx].record_emitted_text(&ghost);
            self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
            self.maybe_dispatch_neural_ghost(idx);
            return self.build_snapshot(idx, true, ghost);
        }
        self.commit_candidate_global(idx, global_index, now_epoch_secs, false)
    }

    /// Returns a lazy slice `offset..offset+limit` from the session's active ranked candidate list
    /// without mutating pagination state (for iOS continuous horizontal/vertical scrolling).
    #[must_use]
    pub fn candidates_slice(
        &self,
        session_id: u64,
        offset: usize,
        limit: usize,
    ) -> CandidateSliceResponse {
        let Some(sess) = self.sessions.iter().find(|s| s.id == session_id) else {
            return CandidateSliceResponse::default();
        };
        let total = sess.all_candidates.len();
        if offset >= total || limit == 0 {
            return CandidateSliceResponse {
                offset: offset.min(total),
                total_candidates: total,
                candidates: Vec::new(),
                candidate_tones: Vec::new(),
            };
        }
        let end = offset.saturating_add(limit).min(total);
        let slice = sess.all_candidates[offset..end].to_vec();
        let first_syl = Self::first_syllable_hint(&sess.raw_buffer, self.config.scheme);
        let tones = Self::compute_candidate_tones(&slice, &first_syl);
        CandidateSliceResponse {
            offset,
            total_candidates: total,
            candidates: slice,
            candidate_tones: tones,
        }
    }

    /// Demotes or purges the learned personal-dictionary entry corresponding to `global_index` in
    /// the active composing session (long-press delete/demote on mobile) and recomputes candidates.
    pub fn demote_candidate_global(
        &mut self,
        session_id: u64,
        global_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        let Some(chosen) = self.sessions[idx].all_candidates.get(global_index).cloned() else {
            return self.build_snapshot(idx, false, String::new());
        };
        let raw_buf = self.sessions[idx].raw_buffer.clone();
        let consumed = chosen.consumed_bytes.min(raw_buf.len());
        let reading_slice = if consumed > 0 && raw_buf.is_char_boundary(consumed) {
            &raw_buf[..consumed]
        } else {
            raw_buf.as_str()
        };
        let normalized_reading: String = reading_slice
            .chars()
            .filter(char::is_ascii_alphabetic)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let replacement_hint = self.sessions[idx]
            .all_candidates
            .iter()
            .enumerate()
            .find(|(i, c)| {
                *i != global_index
                    && c.text != chosen.text
                    && !matches!(c.kind, MatchKind::Completion | MatchKind::Emoji)
            })
            .map(|(_, c)| c.text.clone());

        if !normalized_reading.is_empty() && !chosen.text.is_empty() {
            self.user_store
                .demote_or_purge_misrecognition(&normalized_reading, &chosen.text);
            if let Some(alt) = replacement_hint {
                self.user_store
                    .record_negative_feedback(&normalized_reading, &chosen.text, &alt);
            }
            self.sessions[idx].decode_cache.clear();
        }
        let mut resp = self.recompute_session(idx, now_epoch_secs);
        resp.toast_override = format!("已降低「{}」权重", chosen.text);
        resp
    }

    /// Replaces the active session's raw composing buffer (used for interactive syllable splitting
    /// with `'` or truncating back to an earlier syllable on mobile) and recomputes candidates.
    pub fn edit_preedit_raw(
        &mut self,
        session_id: u64,
        new_raw: &str,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        let cleaned: String = new_raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '\'')
            .collect();
        self.sessions[idx].raw_buffer = cleaned;
        self.sessions[idx].touch_hints.clear();
        self.sessions[idx].decode_cache.clear();
        self.recompute_session(idx, now_epoch_secs)
    }

    fn first_syllable_hint(raw_buffer: &str, scheme: ShuangpinScheme) -> String {
        if raw_buffer.is_empty() {
            return String::new();
        }
        let seg = format_segmented_preedit(raw_buffer, scheme);
        seg.split([' ', '\''])
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase()
    }

    fn compute_candidate_tones(candidates: &[Candidate], first_syllable: &str) -> Vec<u8> {
        candidates
            .iter()
            .map(|c| {
                c.text
                    .chars()
                    .next()
                    .map_or(0, |ch| char_tone_mask_for_syllable(ch, first_syllable))
            })
            .collect()
    }

    /// One-shot stateless decode helper used by CLI and offline benchmark harnesses.
    #[must_use]
    pub fn decode_stateless(
        &self,
        raw_input: &str,
        left_context: &str,
        app_bundle_id: &str,
    ) -> Vec<Candidate> {
        let ctx = DecodeContext {
            left_context,
            app_bundle_id,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs: 0,
            touch_hints: &[],
        };
        self.decoder
            .decode(raw_input, &self.lexicon, &self.user_store, &ctx)
    }

    #[allow(clippy::too_many_lines)]
    fn handle_composing_control_key(
        &mut self,
        idx: usize,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        let ch = event.ascii_char;
        let total = self.sessions[idx].all_candidates.len();
        let page_size = self.effective_page_size(idx);
        let grid = self.sessions[idx].grid_expanded;

        match event.virtual_key() {
            VirtualKey::Space => {
                let sel = self.sessions[idx].selected_global_idx;
                return Some(self.commit_candidate_global(idx, sel, now_epoch_secs, true));
            }
            VirtualKey::Return => {
                let mut raw_out = std::mem::take(&mut self.sessions[idx].partial_prefix);
                raw_out.push_str(&std::mem::take(&mut self.sessions[idx].raw_buffer));
                self.sessions[idx].clear_composing();
                let out = apply_boundary_pangu_spacing(
                    &self.sessions[idx].left_context,
                    &raw_out,
                    self.config.pangu_spacing,
                );
                self.sessions[idx].record_emitted_text(&out);
                return Some(EngineResponse {
                    handled: true,
                    committed_text: out,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
            VirtualKey::Delete => {
                if self.sessions[idx].raw_buffer.is_empty() {
                    self.sessions[idx].partial_prefix.pop();
                } else {
                    self.sessions[idx].raw_buffer.pop();
                    self.sessions[idx].touch_hints.pop();
                    self.sessions[idx].full_sentence_keys.pop();
                }
                return Some(self.recompute_session(idx, now_epoch_secs));
            }
            VirtualKey::Escape => {
                if grid {
                    self.sessions[idx].grid_expanded = false;
                    return Some(self.build_snapshot(idx, true, String::new()));
                }
                self.sessions[idx].clear_composing();
                return Some(EngineResponse {
                    handled: true,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
            VirtualKey::Tab if total >= 1 => {
                if !event.shift {
                    if let Some(comp) = self.sessions[idx].tab_completion.take() {
                        return Some(self.commit_candidate_value(idx, &comp, 0, now_epoch_secs));
                    }
                    let cur = self.sessions[idx].selected_global_idx.min(total - 1);
                    let cur_text = &self.sessions[idx].all_candidates[cur].text;
                    if self.lexicon.next_clause_completion(cur_text).is_some()
                        || self.user_store.predict_next_phrase(cur_text).is_some()
                    {
                        return Some(self.commit_candidate_global(idx, cur, now_epoch_secs, false));
                    }
                }
                if total > 1 {
                    let cur = self.sessions[idx].selected_global_idx;
                    if let Some(prev) = self.sessions[idx].typo_rollback_prev_idx.take() {
                        self.sessions[idx].selected_global_idx = prev.min(total - 1);
                    } else if self.sessions[idx].all_candidates[cur].kind
                        == MatchKind::TypoCorrected
                    {
                        if let Some(exact_idx) =
                            self.sessions[idx].all_candidates.iter().position(|c| {
                                matches!(c.kind, MatchKind::Exact | MatchKind::CodeSwitch)
                            })
                        {
                            self.sessions[idx].typo_rollback_prev_idx = Some(cur);
                            self.sessions[idx].selected_global_idx = exact_idx;
                        } else {
                            self.sessions[idx].selected_global_idx = (cur + 1) % total;
                        }
                    } else {
                        self.sessions[idx].selected_global_idx = (cur + 1) % total;
                    }
                    self.sessions[idx].user_touched_candidates = true;
                    return Some(self.build_snapshot(idx, true, String::new()));
                }
            }
            VirtualKey::Down if total > 0 => {
                self.sessions[idx].user_touched_candidates = true;
                if !grid && total > page_size {
                    self.sessions[idx].grid_expanded = true;
                } else if grid {
                    let next = self.sessions[idx].selected_global_idx + 5;
                    self.sessions[idx].selected_global_idx =
                        if next < total { next } else { total - 1 };
                } else {
                    self.sessions[idx].selected_global_idx =
                        (self.sessions[idx].selected_global_idx + 1) % total;
                }
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Up if total > 0 => {
                self.sessions[idx].user_touched_candidates = true;
                let cur = self.sessions[idx].selected_global_idx;
                if grid {
                    if cur < 5 {
                        self.sessions[idx].grid_expanded = false;
                    } else {
                        self.sessions[idx].selected_global_idx = cur - 5;
                    }
                } else {
                    self.sessions[idx].selected_global_idx =
                        if cur == 0 { total - 1 } else { cur - 1 };
                }
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Right if total > 0 => {
                self.sessions[idx].user_touched_candidates = true;
                self.sessions[idx].selected_global_idx =
                    (self.sessions[idx].selected_global_idx + 1) % total;
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Left if total > 0 => {
                self.sessions[idx].user_touched_candidates = true;
                let cur = self.sessions[idx].selected_global_idx;
                self.sessions[idx].selected_global_idx = if cur == 0 { total - 1 } else { cur - 1 };
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::PageDown if total > page_size => {
                self.sessions[idx].user_touched_candidates = true;
                let next_page =
                    ((self.sessions[idx].selected_global_idx / page_size) + 1) * page_size;
                self.sessions[idx].selected_global_idx =
                    if next_page < total { next_page } else { 0 };
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::PageUp if total > page_size => {
                self.sessions[idx].user_touched_candidates = true;
                let cur_page = self.sessions[idx].selected_global_idx / page_size;
                self.sessions[idx].selected_global_idx = cur_page.saturating_sub(1) * page_size;
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            _ => {}
        }

        // Configurable candidate page-turning shortcuts (`-`/`=`, `[`/`]`, `,`/`.`).
        let is_next_page_key = (self.config.minus_equal_paging && ch == b'=')
            || (self.config.bracket_paging && ch == b']')
            || (self.config.comma_period_paging && ch == b'.');
        let is_prev_page_key = (self.config.minus_equal_paging && ch == b'-')
            || (self.config.bracket_paging && ch == b'[')
            || (self.config.comma_period_paging && ch == b',');
        if is_next_page_key && total > page_size {
            self.sessions[idx].user_touched_candidates = true;
            let next_page = ((self.sessions[idx].selected_global_idx / page_size) + 1) * page_size;
            self.sessions[idx].selected_global_idx = if next_page < total { next_page } else { 0 };
            return Some(self.build_snapshot(idx, true, String::new()));
        }
        if is_prev_page_key && total > page_size {
            self.sessions[idx].user_touched_candidates = true;
            let cur_page = self.sessions[idx].selected_global_idx / page_size;
            self.sessions[idx].selected_global_idx = cur_page.saturating_sub(1) * page_size;
            return Some(self.build_snapshot(idx, true, String::new()));
        }

        // Optional `;` / `'` quick selection of 2nd and 3rd candidates (Sogou/Doubao/Rime style).
        if self.config.semicolon_apostrophe_select && !grid {
            let page_start = (self.sessions[idx].selected_global_idx / page_size) * page_size;
            if ch == b';'
                && self.config.scheme != ShuangpinScheme::Microsoft
                && page_size >= 2
                && page_start + 1 < total
            {
                return Some(self.commit_candidate_global(
                    idx,
                    page_start + 1,
                    now_epoch_secs,
                    false,
                ));
            }
            if ch == b'\'' && page_size >= 3 && page_start + 2 < total {
                return Some(self.commit_candidate_global(
                    idx,
                    page_start + 2,
                    now_epoch_secs,
                    false,
                ));
            }
        }

        // Digit selection:
        // - In 5x5 grid: `1..=5` selects column `0..5` on the currently highlighted row!
        // - In compact bar: `1..=bar_size` selects on the current bar page!
        if (b'1'..=b'9').contains(&ch) {
            let rel = usize::from(ch - b'1');
            if grid {
                if rel < 5 {
                    let row_start = (self.sessions[idx].selected_global_idx / 5) * 5;
                    let global_idx = row_start + rel;
                    if global_idx < total {
                        return Some(self.commit_candidate_global(
                            idx,
                            global_idx,
                            now_epoch_secs,
                            false,
                        ));
                    }
                }
            } else if rel < page_size {
                let page_start = (self.sessions[idx].selected_global_idx / page_size) * page_size;
                let global_idx = page_start + rel;
                if global_idx < total {
                    return Some(self.commit_candidate_global(
                        idx,
                        global_idx,
                        now_epoch_secs,
                        false,
                    ));
                }
            }
        }

        // Period `.` when composing a pure Chinese phrase commits candidate #1 + `。`!
        if self.config.chinese_punctuation
            && ch == b'.'
            && !self.sessions[idx]
                .raw_buffer
                .bytes()
                .any(|b| b.is_ascii_digit())
            && self.sessions[idx]
                .all_candidates
                .first()
                .is_some_and(|c| c.kind != MatchKind::CodeSwitch)
        {
            let sel = self.sessions[idx].selected_global_idx;
            let mut resp = self.commit_candidate_global(idx, sel, now_epoch_secs, true);
            if !self.sessions[idx].raw_buffer.is_empty() {
                let tail = self.commit_candidate_global(idx, 0, now_epoch_secs, false);
                resp.committed_text.push_str(&tail.committed_text);
            }
            resp.committed_text.push('。');
            self.sessions[idx].record_emitted_text("。");
            return Some(resp);
        }

        None
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn record_recompute_burst(&mut self, idx: usize, raw_clone: &str) -> (u64, bool) {
        let now_inst = Instant::now();
        let raw_len = raw_clone.len();
        let gap_ms = self.sessions[idx]
            .last_recompute_at
            .map(|prev| now_inst.saturating_duration_since(prev).as_millis() as f32);
        self.sessions[idx].last_recompute_at = Some(now_inst);

        if let Some(g) = gap_ms {
            if g < 360.0 {
                let ema = &mut self.sessions[idx].ema_key_gap_ms;
                *ema = if *ema <= 0.0 {
                    g
                } else {
                    0.65 * *ema + 0.35 * g
                };
            } else if g >= 600.0 {
                self.sessions[idx].ema_key_gap_ms = 0.0;
            }
        }

        let burst_coalesce_ms = if gap_ms.is_some_and(|g| g < 320.0) && raw_len >= 3 {
            let ema = self.sessions[idx].ema_key_gap_ms;
            let adaptive = (ema * 1.30).round() as u64;
            adaptive.clamp(95, 215)
        } else {
            0
        };

        if raw_len < self.sessions[idx].last_route_a_checkpoint_len {
            self.sessions[idx].last_route_a_checkpoint_len = 0;
        }
        let lower_raw = raw_clone.to_ascii_lowercase();
        let need_cp = burst_coalesce_ms > 0
            && raw_len.saturating_sub(self.sessions[idx].last_route_a_checkpoint_len) >= 22
            && (chime_phonetics::can_segment_exact(&lower_raw)
                || !has_incomplete_syllable_tail(&lower_raw));
        if need_cp {
            self.sessions[idx].last_route_a_checkpoint_len = raw_len;
        }
        (burst_coalesce_ms, need_cp)
    }

    fn effective_left_context(&self, idx: usize) -> String {
        const MAX_CTX_CHARS: usize = 128;
        let app_id = &self.sessions[idx].app_bundle_id;
        let direct_left = &self.sessions[idx].left_context;
        let direct_chars = direct_left.chars().count();
        let mut effective_left = String::new();
        // Always supplement short AX line context with recent per-app rolling commits (not only
        // when AX returns empty, `clade:RFC-64` M2.6), deduplicating any trailing overlap and
        // preserving `\n` turn boundaries within the 128-char window.
        if direct_chars < MAX_CTX_CHARS
            && !app_id.is_empty()
            && let Some((rolling, ts)) = self.app_rolling_context.get(app_id)
            && Instant::now().saturating_duration_since(*ts) < Duration::from_mins(20)
            && !rolling.trim().is_empty()
        {
            if direct_left.trim().is_empty() || rolling.ends_with(direct_left.as_str()) {
                let char_cnt = rolling.chars().count();
                if char_cnt > MAX_CTX_CHARS {
                    effective_left.extend(rolling.chars().skip(char_cnt - MAX_CTX_CHARS));
                } else {
                    effective_left.push_str(rolling);
                }
            } else {
                let budget = MAX_CTX_CHARS.saturating_sub(direct_chars + 1);
                if budget > 0 {
                    let r_chars = rolling.chars().count();
                    let prefix: String = if r_chars > budget {
                        rolling.chars().skip(r_chars - budget).collect()
                    } else {
                        rolling.clone()
                    };
                    effective_left.push_str(&prefix);
                    if !prefix.ends_with('\n') && !direct_left.starts_with('\n') {
                        effective_left.push('\n');
                    }
                }
                effective_left.push_str(direct_left);
            }
        } else {
            effective_left.push_str(direct_left);
        }
        effective_left.push_str(&self.sessions[idx].partial_prefix);
        effective_left
    }

    fn recompute_empty_buffer(&mut self, idx: usize) -> EngineResponse {
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.cancel_in_flight_route_a();
        }
        if !self.sessions[idx].partial_prefix.is_empty() {
            let raw_committed = std::mem::take(&mut self.sessions[idx].partial_prefix);
            self.sessions[idx].clear_composing();
            let committed = apply_boundary_pangu_spacing(
                &self.sessions[idx].left_context,
                &raw_committed,
                self.config.pangu_spacing,
            );
            self.sessions[idx].record_emitted_text(&committed);
            self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
            return self.build_snapshot(idx, true, committed);
        }
        self.sessions[idx].all_candidates.clear();
        self.build_snapshot(idx, true, String::new())
    }

    #[allow(clippy::too_many_lines)]
    fn recompute_session(&mut self, idx: usize, now_epoch_secs: u64) -> EngineResponse {
        self.sessions[idx].generation_id = self.sessions[idx].generation_id.saturating_add(1);
        self.sessions[idx].selected_global_idx = 0;
        self.sessions[idx].grid_expanded = false;
        self.sessions[idx].ghost_suggestion = None;
        self.sessions[idx].ghost_dismissed = false;
        self.sessions[idx].typo_rollback_prev_idx = None;
        #[cfg(feature = "neural-mlx")]
        {
            self.sessions[idx].pending_route_a_gen = None;
            self.sessions[idx].pending_tier2_gen = None;
        }

        if self.sessions[idx].raw_buffer.is_empty() {
            return self.recompute_empty_buffer(idx);
        }

        let raw_clone = self.sessions[idx].raw_buffer.clone();
        #[cfg(feature = "neural-mlx")]
        let (burst_coalesce_ms, need_cache_checkpoint) =
            self.record_recompute_burst(idx, &raw_clone);
        let app_clone = self.sessions[idx].app_bundle_id.clone();
        let effective_left = self.effective_left_context(idx);

        let touch_hints_clone = self.sessions[idx].touch_hints.clone();
        let ctx = DecodeContext {
            left_context: &effective_left,
            app_bundle_id: &app_clone,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs,
            touch_hints: &touch_hints_clone,
        };
        #[cfg(feature = "neural-mlx")]
        let mut cands = self.decoder.decode_incremental(
            &raw_clone,
            &self.lexicon,
            &self.user_store,
            &ctx,
            &mut self.sessions[idx].decode_cache,
        );
        #[cfg(not(feature = "neural-mlx"))]
        let cands = self.decoder.decode_incremental(
            &raw_clone,
            &self.lexicon,
            &self.user_store,
            &ctx,
            &mut self.sessions[idx].decode_cache,
        );

        #[cfg(feature = "neural-mlx")]
        if !self.sessions[idx].user_touched_candidates
            && self.sessions[idx].partial_prefix.is_empty()
            && let Some(worker) = &self.async_reranker
        {
            match self.dispatch_route_a(
                worker,
                self.sessions[idx].id,
                self.sessions[idx].generation_id,
                &app_clone,
                &effective_left,
                !self.sessions[idx].right_context.trim().is_empty(),
                &raw_clone,
                now_epoch_secs,
                burst_coalesce_ms,
                need_cache_checkpoint,
                &cands,
            ) {
                RouteADispatch::Sync(route_a_cands) => {
                    cands = route_a_cands;
                    if worker.has_tier2() {
                        self.sessions[idx].pending_tier2_gen =
                            Some(self.sessions[idx].generation_id);
                    }
                }
                RouteADispatch::PendingAsync => {
                    // Frame-0 fast return: render Stage-1 immediately without blocking the macOS
                    // main thread; record `pending_route_a_gen` so Space/punctuation commit can
                    // flush any coalescing decode cleanly instead of falling back to Stage-1.
                    self.sessions[idx].pending_route_a_gen = Some(self.sessions[idx].generation_id);
                    if worker.has_tier2() {
                        self.sessions[idx].pending_tier2_gen =
                            Some(self.sessions[idx].generation_id);
                    }
                }
                RouteADispatch::SkipMidSyllable => {
                    // User is mid-syllable on a trailing consonant that will be superseded in
                    // ~40ms.
                }
                RouteADispatch::NotEligible => {
                    cands = Self::rerank_candidates_with_budget(
                        worker,
                        self.sessions[idx].id,
                        self.sessions[idx].generation_id,
                        app_clone,
                        effective_left,
                        &raw_clone,
                        cands,
                        self.tuning.timing,
                    );
                }
            }
        }
        self.sessions[idx].all_candidates = cands;
        self.inject_live_entity_stage1_matches(idx, &raw_clone);
        // Sacred Bar Exactness Invariant: extract ALL `MatchKind::Completion` candidates out of
        // `all_candidates` into `tab_completion` so Space / `1..9` / mouse selection NEVER commit
        // untyped characters; continuations/completions trigger EXCLUSIVELY via `Tab`.
        self.sessions[idx].tab_completion =
            extract_tab_only_completion(&mut self.sessions[idx].all_candidates);
        self.apply_emoji_suggestions(idx);

        self.build_snapshot(idx, true, String::new())
    }

    /// Surfaces exact or prefix-matched RAM-only live screen/clipboard entities (`BidirEditTagger`,
    /// `Clade`, `陈晓岚`) directly into Frame-0 Stage-1 candidates so they appear with zero latency
    /// even when absent from the static lexicon.
    fn inject_live_entity_stage1_matches(&mut self, idx: usize, raw_clone: &str) {
        if self.live_context_entities.is_empty() || raw_clone.len() < 2 {
            return;
        }
        let raw_clean: String = raw_clone
            .bytes()
            .filter(|b| *b != b'\'')
            .map(|b| char::from(b.to_ascii_lowercase()))
            .collect();
        if raw_clean.len() < 2 {
            return;
        }
        let now = Instant::now();
        let top_score = self.sessions[idx]
            .all_candidates
            .first()
            .map_or(0.0, |c| c.score);
        let mut exact_hits: Vec<String> = Vec::new();
        let mut prefix_hits: Vec<String> = Vec::new();
        for entry in self.live_context_entities.iter().rev() {
            if now.saturating_duration_since(entry.last_seen) >= Duration::from_mins(10) {
                continue;
            }
            let surf = &entry.surface;
            let key = &entry.compact_key;
            if key == &raw_clean {
                if !exact_hits.contains(surf) {
                    exact_hits.push(surf.clone());
                }
            } else if entry.is_ascii
                && raw_clean.len() >= 4
                && key.len() > raw_clean.len()
                && key.starts_with(&raw_clean)
                && !chime_phonetics::can_segment_exact(&raw_clean)
                && !prefix_hits.contains(surf)
                && prefix_hits.len() < 2
            {
                prefix_hits.push(surf.clone());
            }
        }
        let cands = &mut self.sessions[idx].all_candidates;
        for surf in exact_hits.into_iter().rev() {
            if let Some(pos) = cands
                .iter()
                .position(|c| c.text == surf && c.consumed_bytes == raw_clone.len())
            {
                let mut item = cands.remove(pos);
                item.score = top_score + 0.50;
                item.kind = MatchKind::Exact;
                cands.insert(0, item);
            } else {
                cands.insert(
                    0,
                    Candidate {
                        text: surf,
                        score: top_score + 0.50,
                        kind: MatchKind::Exact,
                        consumed_bytes: raw_clone.len(),
                    },
                );
            }
        }
        for surf in prefix_hits {
            if !cands.iter().any(|c| c.text == surf) {
                let insert_at = cands.len().min(1);
                cands.insert(
                    insert_at,
                    Candidate {
                        text: surf,
                        score: top_score - 0.15,
                        kind: MatchKind::Completion,
                        consumed_bytes: raw_clone.len(),
                    },
                );
            }
        }
    }

    fn apply_emoji_suggestions(&mut self, idx: usize) {
        let raw = self.sessions[idx].raw_buffer.clone();
        let is_dev = UserStore::is_developer_app(&self.sessions[idx].app_bundle_id);
        let now_dt_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        datetime::inject_date_time_candidates(
            &mut self.sessions[idx].all_candidates,
            &raw,
            now_dt_secs,
            self.config.date_time_shortcuts,
        );
        emoji::inject_emoji_and_kaomoji(
            &mut self.sessions[idx].all_candidates,
            &raw,
            emoji::EmojiSuggestionOptions {
                emoji_enabled: self.config.emoji_suggestions,
                kaomoji_enabled: self.config.kaomoji_suggestions,
                suppress_in_ide: self.config.suppress_emoji_in_ide,
                is_developer_app: is_dev,
            },
        );
    }

    #[allow(clippy::too_many_lines)]
    fn commit_candidate_global(
        &mut self,
        idx: usize,
        global_idx: usize,
        now_epoch_secs: u64,
        allow_route_a_flush: bool,
    ) -> EngineResponse {
        // Only allow a fast Route-A flush when blind touch-typing hits Space/punctuation
        // immediately (`<= 80 ms`) AND the user has NOT touched the candidate bar or selected any
        // partial prefix. Any manual selection, navigation, or visible pause commits strictly
        // WYSIWYG!
        #[cfg(not(feature = "neural-mlx"))]
        let _ = allow_route_a_flush;
        #[cfg(feature = "neural-mlx")]
        if allow_route_a_flush
            && global_idx == 0
            && !self.sessions[idx].user_touched_candidates
            && self.sessions[idx].partial_prefix.is_empty()
            && !self.sessions[idx].raw_buffer.is_empty()
        {
            let route_a_pending =
                self.sessions[idx].pending_route_a_gen == Some(self.sessions[idx].generation_id);
            if route_a_pending {
                let within_legacy_window = self.sessions[idx].last_recompute_at.is_some_and(|t| {
                    t.elapsed() <= Duration::from_millis(self.tuning.timing.commit_flush_max_age_ms)
                });
                if self.tuning.timing.flush_whenever_route_a_pending || within_legacy_window {
                    self.sessions[idx].pending_route_a_gen = None;
                    self.sessions[idx].pending_tier2_gen = None;
                    let session_id = self.sessions[idx].id;
                    let generation_id = self.sessions[idx].generation_id;
                    if let Some(ra) = self.async_reranker.as_ref().and_then(|worker| {
                        worker.flush_and_wait_route_a(
                            session_id,
                            generation_id,
                            Duration::from_millis(self.tuning.timing.commit_flush_timeout_ms),
                        )
                    }) && !ra.candidates.is_empty()
                    {
                        self.counters.inc_commit_route_a_flushed();
                        let app_bundle_id = self.sessions[idx].app_bundle_id.clone();
                        let effective_left = self.effective_left_context(idx);
                        let raw_clone = self.sessions[idx].raw_buffer.clone();
                        let mut displayed = self.sessions[idx].all_candidates.clone();
                        emoji::strip_emoji_candidates(&mut displayed);
                        self.sessions[idx].all_candidates = self.merge_route_a_candidates(
                            &app_bundle_id,
                            &effective_left,
                            &raw_clone,
                            now_epoch_secs,
                            &displayed,
                            ra.candidates,
                        );
                    } else {
                        self.counters.inc_commit_route_a_timeout();
                    }
                } else {
                    self.counters.inc_commit_stage1_under_80ms();
                }
            } else if self.async_reranker.is_some() {
                self.counters.inc_commit_route_a_ready();
            } else {
                self.counters.inc_commit_stage1_only();
            }
        }

        let Some(chosen) = self.sessions[idx].all_candidates.get(global_idx).cloned() else {
            return EngineResponse::default();
        };
        self.commit_candidate_value(idx, &chosen, global_idx, now_epoch_secs)
    }

    #[allow(clippy::too_many_lines)]
    fn commit_candidate_value(
        &mut self,
        idx: usize,
        chosen: &Candidate,
        global_idx: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        // Step-by-step partial prefix selection (`consumed_bytes < raw_buffer.len()`)!
        let consume = chosen
            .consumed_bytes
            .min(self.sessions[idx].raw_buffer.len());
        if consume > 0 && consume < self.sessions[idx].raw_buffer.len() {
            let prefix_keys = self.sessions[idx].raw_buffer[..consume].to_ascii_lowercase();
            let app_id = self.sessions[idx].app_bundle_id.clone();
            self.user_store
                .record_commit(&prefix_keys, &chosen.text, &app_id, now_epoch_secs);
            self.sessions[idx].user_touched_candidates = true;
            self.sessions[idx].partial_prefix.push_str(&chosen.text);
            self.sessions[idx].raw_buffer.drain(..consume);
            let hint_consume = consume.min(self.sessions[idx].touch_hints.len());
            self.sessions[idx].touch_hints.drain(..hint_consume);
            return self.recompute_session(idx, now_epoch_secs);
        }

        // Full completion of the sentence!
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.cancel_in_flight_route_a();
        }
        let tail_reading = std::mem::take(&mut self.sessions[idx].raw_buffer);
        let full_keys = std::mem::take(&mut self.sessions[idx].full_sentence_keys);
        let partial_prefix = std::mem::take(&mut self.sessions[idx].partial_prefix);

        // Emoji & Kaomoji commits stay 100% clean: never penalize #1 Chinese word, never record
        // SQLite habits/bigrams, and never pollute the neural LM left context!
        if chosen.kind == MatchKind::Emoji {
            let mut output = String::new();
            if !partial_prefix.is_empty() {
                let spaced_prefix = apply_boundary_pangu_spacing(
                    &self.sessions[idx].left_context,
                    &partial_prefix,
                    self.config.pangu_spacing,
                );
                self.sessions[idx].record_emitted_text(&spaced_prefix);
                output.push_str(&spaced_prefix);
            }
            output.push_str(&chosen.text);
            self.sessions[idx].clear_composing();
            self.sessions[idx].ghost_suggestion = None;
            return self.build_snapshot(idx, true, output);
        }

        let mut final_text = partial_prefix;
        final_text.push_str(&chosen.text);
        let app_id = self.sessions[idx].app_bundle_id.clone();

        let learn_key = if full_keys.is_empty() {
            &tail_reading
        } else {
            &full_keys
        };
        let is_ephemeral_dt =
            datetime::is_ephemeral_date_time_expansion(&tail_reading, &chosen.text);
        let top_rejected_pair = if !is_ephemeral_dt
            && global_idx > 0
            && let Some(top_rejected) = self.sessions[idx].all_candidates.first()
            && top_rejected.consumed_bytes == chosen.consumed_bytes
        {
            Some(top_rejected.text.clone())
        } else {
            None
        };
        let auto_commit_override = if !is_ephemeral_dt
            && top_rejected_pair.is_none()
            && let Some((prev_reading, prev_word)) = &self.sessions[idx].last_auto_committed
            && *prev_reading == full_keys
            && *prev_word != final_text
        {
            Some(prev_word.clone())
        } else {
            None
        };
        let high_info_entity = !is_ephemeral_dt
            && (top_rejected_pair.is_some() || auto_commit_override.is_some())
            && voice_bridge::is_high_information_entity(&self.lexicon, &final_text);

        let now_ms = now_epoch_secs.saturating_mul(1000);
        let last_voice_log_id = self.sessions[idx].last_voice_log_id;
        let voice_repair_span = if let Some((voice_text, voice_ts)) =
            self.sessions[idx].last_voice_commit.as_ref()
            && now_epoch_secs.saturating_sub(*voice_ts) <= 60
        {
            find_phonetic_repair_span(voice_text, &final_text)
        } else {
            None
        };
        let voice_repair_wrong_reading = voice_repair_span
            .as_deref()
            .and_then(voice_bridge::derive_entity_reading);
        let prev_word = self.sessions[idx].last_committed_word.clone();
        let left_ctx_snapshot = self.sessions[idx].left_context.clone();
        let record_training = self.config.record_training_samples;
        let record_timeline = record_training || self.config.voice.debug_mode;

        // Batch all per-commit SQLite WAL writes into a single atomic transaction (`clade:RFC-64`
        // M4.5).
        self.user_store.with_batch_transaction(|store| {
            if !is_ephemeral_dt {
                if let Some(ref rejected) = top_rejected_pair {
                    store.record_negative_feedback(&tail_reading, rejected, &chosen.text);
                } else if let Some(ref prev_word_rej) = auto_commit_override {
                    store.record_negative_feedback(&full_keys, prev_word_rej, &final_text);
                }
                store.record_commit(learn_key, &final_text, &app_id, now_epoch_secs);
            }

            if let Some(ref wrong_span) = voice_repair_span {
                if let Some(ref wrong_reading) = voice_repair_wrong_reading {
                    store.demote_or_purge_misrecognition(wrong_reading, wrong_span);
                }
                store.record_commit(learn_key, &final_text, &app_id, now_epoch_secs);
                store.record_commit(learn_key, &final_text, &app_id, now_epoch_secs);
                store.record_timeline_event(
                    now_ms,
                    "keyboard_repair",
                    &app_id,
                    &final_text,
                    wrong_span,
                    &final_text,
                    last_voice_log_id,
                );
            } else if record_timeline {
                store.record_timeline_event(now_ms, "keyboard", &app_id, &final_text, "", "", 0);
            }

            if !prev_word.is_empty() {
                store.record_bigram(&prev_word, &final_text, now_epoch_secs);
            }

            if record_training {
                store.record_typing_sample(
                    &TypingSample {
                        left_context: left_ctx_snapshot,
                        raw_keys: learn_key.clone(),
                        committed_surface: final_text.clone(),
                        app_bundle_id: app_id.clone(),
                    },
                    now_epoch_secs,
                );
            }
        });

        if high_info_entity || voice_repair_span.is_some() {
            let _ = self.promote_live_entity(&final_text);
        }
        self.sessions[idx]
            .last_committed_word
            .clone_from(&final_text);
        self.record_session_entity(&final_text);

        let spaced_output = apply_boundary_pangu_spacing(
            &self.sessions[idx].left_context,
            &final_text,
            self.config.pangu_spacing,
        );
        self.sessions[idx].last_auto_committed = Some((learn_key.clone(), final_text));
        self.sessions[idx].record_emitted_text(&spaced_output);
        let rolling_app = self.sessions[idx].app_bundle_id.clone();
        self.record_app_rolling_context(&rolling_app, &spaced_output);
        self.sessions[idx].clear_composing();
        self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
        self.maybe_dispatch_neural_ghost(idx);

        self.build_snapshot(idx, true, spaced_output)
    }

    pub(crate) fn record_app_rolling_context(&mut self, app_bundle_id: &str, text: &str) {
        if app_bundle_id.is_empty()
            || text.is_empty()
            || sanitize::is_sensitive_or_secret_text(text)
        {
            return;
        }
        append_block_sliding_window(&mut self.app_rolling_context, app_bundle_id, text);
        append_block_sliding_window(&mut self.app_discourse_history, app_bundle_id, text);
    }

    pub(crate) fn record_app_discourse_history(&mut self, app_bundle_id: &str, text: &str) {
        if app_bundle_id.is_empty()
            || text.is_empty()
            || sanitize::is_sensitive_or_secret_text(text)
        {
            return;
        }
        append_block_sliding_window(&mut self.app_discourse_history, app_bundle_id, text);
    }

    /// Returns the active per-app block-sliding cross-modal discourse history (`[HISTORY]`) if
    /// fresh within the 20-minute session window.
    #[must_use]
    pub fn active_discourse_history(&self, app_bundle_id: &str) -> Option<&str> {
        if app_bundle_id.is_empty() {
            return None;
        }
        self.app_discourse_history
            .get(app_bundle_id)
            .filter(|(hist, ts)| !hist.trim().is_empty() && ts.elapsed() < Duration::from_mins(20))
            .map(|(hist, _)| hist.as_str())
    }

    fn effective_page_size(&self, idx: usize) -> usize {
        if self.sessions[idx].grid_expanded {
            25
        } else {
            self.config.page_size.max(1)
        }
    }

    fn record_session_entity(&mut self, text: &str) {
        let trimmed = text.trim();
        let char_len = trimmed.chars().count();
        if !(2..=6).contains(&char_len) {
            return;
        }
        let has_cjk = trimmed
            .chars()
            .any(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c));
        if !has_cjk {
            return;
        }
        // Skip purely functional short words (`我们`, `这个`, `可以`, `不是`, `什么`, etc.).
        if trimmed.chars().all(|c| {
            matches!(
                c,
                '的' | '地'
                    | '得'
                    | '了'
                    | '在'
                    | '是'
                    | '有'
                    | '和'
                    | '不'
                    | '也'
                    | '就'
                    | '都'
                    | '我'
                    | '你'
                    | '他'
                    | '她'
                    | '它'
                    | '们'
                    | '这'
                    | '那'
                    | '个'
                    | '一'
                    | '么'
                    | '什'
                    | '可'
                    | '以'
                    | '要'
                    | '会'
                    | '能'
                    | '到'
                    | '上'
                    | '下'
                    | '里'
                    | '去'
                    | '来'
                    | '对'
                    | '说'
                    | '看'
                    | '好'
                    | '很'
                    | '把'
                    | '被'
                    | '给'
                    | '吗'
                    | '呢'
                    | '吧'
                    | '啊'
            )
        }) {
            return;
        }
        let now = Instant::now();
        self.recent_entities.retain(|(e, ts)| {
            e != trimmed && now.saturating_duration_since(*ts) < Duration::from_mins(30)
        });
        if self.recent_entities.len() >= 64 {
            self.recent_entities.pop_front();
        }
        self.recent_entities.push_back((trimmed.to_string(), now));
    }

    #[cfg(feature = "neural-mlx")]
    fn active_session_entities(&self) -> Vec<String> {
        let now = Instant::now();
        self.recent_entities
            .iter()
            .filter(|(_, ts)| now.saturating_duration_since(*ts) < Duration::from_mins(30))
            .map(|(e, _)| e.clone())
            .collect()
    }

    #[cfg(feature = "neural-mlx")]
    fn active_dynamic_entities(
        &self,
        lower_raw: &str,
        app_bundle_id: &str,
        now_epoch_secs: u64,
    ) -> Vec<(String, String, f32)> {
        let raw_clean: String = lower_raw.chars().filter(|&c| c != '\'').collect();
        if raw_clean.len() < 2 {
            return Vec::new();
        }
        let mut out: Vec<(String, String, f32)> = Vec::new();
        let now = Instant::now();
        // 1. Live screen/window/clipboard & 1-correction entities (highest priority, both ASCII &
        //    CJK, 10-min TTL, RAM-only).
        let ent_cfg = self.tuning.entity;
        for entry in self.live_context_entities.iter().rev() {
            if now.saturating_duration_since(entry.last_seen) >= Duration::from_mins(10) {
                continue;
            }
            let surf = &entry.surface;
            let key = &entry.compact_key;
            let min_len = if entry.is_ascii { 2 } else { 4 };
            if key.len() >= min_len
                && raw_clean.contains(key.as_str())
                && !out.iter().any(|(_, s, _)| s == surf)
            {
                out.push((key.clone(), surf.clone(), ent_cfg.live_session_boost));
                if out.len() >= 16 {
                    break;
                }
            }
        }
        // 2. Persistent SQLite personal entities (`user_store`).
        if raw_clean.len() >= 4 {
            for item in self
                .user_store
                .matching_personal_entities(&raw_clean, now_epoch_secs, 32)
            {
                if !out.iter().any(|(_, s, _)| s == &item.1) {
                    out.push(item);
                }
            }
        }
        // 3. Recent cross-window committed entities (30-min TTL).
        let overrides: HashMap<&str, &str> = HashMap::new();
        for ent in self.active_session_entities() {
            if out.iter().any(|(_, s, _)| s == &ent) {
                continue;
            }
            if ent.is_ascii() {
                let compact: String = ent
                    .bytes()
                    .filter(u8::is_ascii_alphabetic)
                    .map(|b| char::from(b.to_ascii_lowercase()))
                    .collect();
                if compact.len() >= 3 && raw_clean.contains(&compact) {
                    out.push((compact, ent, ent_cfg.ascii_entity_boost));
                }
            } else if raw_clean.len() >= 4
                && let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&ent, &overrides)
            {
                let compact: String = py_spaced.chars().filter(|c| !c.is_whitespace()).collect();
                if compact.len() >= 4 && raw_clean.contains(&compact) {
                    out.push((compact, ent, ent_cfg.cjk_entity_boost));
                }
            }
        }
        // 4. Curated Lexicon tech English & modern domain terminology bridge (calibrated mild
        //    priors so rare technical compounds & non-frozen tech English survive beam pruning).
        if raw_clean.len() >= 4 {
            let is_dev_app = UserStore::is_developer_app(app_bundle_id);
            for item in self
                .lexicon
                .matching_route_a_domain_hints(&raw_clean, is_dev_app, 10)
            {
                if !out.iter().any(|(_, s, _)| s == &item.1) {
                    out.push(item);
                }
            }
        }
        out
    }

    fn compute_ghost_for_session(&self, idx: usize) -> Option<String> {
        let left = &self.sessions[idx].left_context;
        if let Some(couplet_next) = self.lexicon.next_clause_completion(left) {
            return Some(couplet_next);
        }
        self.user_store.predict_next_phrase(left)
    }

    /// Fires a non-blocking, lowest-priority post-commit neural ghost suggestion job (`EAGLE-1L`
    /// and `SmartPunctHead`) on the Metal GPU worker whenever no deterministic couplet/bigram ghost
    /// is already queued.
    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    const fn maybe_dispatch_neural_ghost(&mut self, _idx: usize) {}

    /// Fires a non-blocking, lowest-priority post-commit neural ghost suggestion job (`EAGLE-1L`
    /// and `SmartPunctHead`) on the Metal GPU worker whenever no deterministic couplet/bigram ghost
    /// is already queued.
    #[cfg(feature = "neural-mlx")]
    fn maybe_dispatch_neural_ghost(&mut self, idx: usize) {
        let enable_eagle = self.config.neural_ghost_tab;
        let enable_smart_punct = self.config.smart_punct_ghost && self.config.chinese_punctuation;
        if !enable_eagle && !enable_smart_punct {
            return;
        }
        let Some(worker) = self.async_reranker.as_ref() else {
            return;
        };
        if !worker.has_neural_ghost() {
            return;
        }
        let sess = &mut self.sessions[idx];
        if sess.is_composing() || sess.ghost_suggestion.is_some() || sess.inline_english_mode {
            return;
        }
        sess.ghost_dismissed = false;
        sess.generation_id = sess.generation_id.wrapping_add(1);
        let _ = worker.try_submit_ghost(chime_neural::GhostJob {
            session_id: sess.id,
            generation_id: sess.generation_id,
            left_context: sess.left_context.clone(),
            enable_eagle,
            enable_smart_punct,
        });
    }

    fn build_snapshot(&self, idx: usize, handled: bool, committed_text: String) -> EngineResponse {
        let sess = &self.sessions[idx];
        let page_size = self.effective_page_size(idx);
        let total = sess.all_candidates.len();
        let total_pages = if total == 0 {
            0
        } else {
            total.div_ceil(page_size)
        };
        let sel = sess.selected_global_idx.min(total.saturating_sub(1));
        let page_index = if total == 0 { 0 } else { sel / page_size };
        let page_start = page_index * page_size;
        let page_end = (page_start + page_size).min(total);
        let page_slice = if total == 0 {
            Vec::new()
        } else {
            sess.all_candidates[page_start..page_end].to_vec()
        };
        let highlighted_index = sel.saturating_sub(page_start);

        let segmented_raw = format_segmented_preedit(&sess.raw_buffer, self.config.scheme);
        let preedit_text = if sess.partial_prefix.is_empty() {
            segmented_raw
        } else if segmented_raw.is_empty() {
            sess.partial_prefix.clone()
        } else {
            format!("{} {}", sess.partial_prefix, segmented_raw)
        };

        let first_syl = Self::first_syllable_hint(&sess.raw_buffer, self.config.scheme);
        let candidate_tones = Self::compute_candidate_tones(&page_slice, &first_syl);

        EngineResponse {
            handled,
            committed_text,
            preedit_text,
            candidates: page_slice,
            highlighted_index,
            page_index,
            total_pages,
            total_candidates: total,
            candidate_tones,
            inline_english_mode: sess.inline_english_mode,
            chinese_punctuation: self.config.chinese_punctuation,
            grid_expanded: sess.grid_expanded,
            ghost_text: sess.ghost_suggestion.clone().unwrap_or_default(),
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            replace_prev_chars: 0,
            toast_override: String::new(),
            generation_id: sess.generation_id,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn handle_inline_english_key(
        &mut self,
        idx: usize,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let ch = event.ascii_char;
        let base_unhandled = EngineResponse {
            handled: false,
            inline_english_mode: true,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            ..EngineResponse::default()
        };

        // 1. Single-key `Backspace` instant undo of the just-applied auto-correction!
        if event.virtual_key() == VirtualKey::Delete {
            if let Some(undo) = self.sessions[idx].en_last_autocorrect.take() {
                let lower_orig = undo.original_word.to_ascii_lowercase();
                if !self.sessions[idx].en_suppressed_words.contains(&lower_orig) {
                    if self.sessions[idx].en_suppressed_words.len() >= 64 {
                        self.sessions[idx].en_suppressed_words.remove(0);
                    }
                    self.sessions[idx].en_suppressed_words.push(lower_orig);
                }
                self.sessions[idx].pop_left_context_chars(undo.emitted_chars);
                self.sessions[idx].record_emitted_text(&undo.original_word);
                self.sessions[idx]
                    .en_word_buffer
                    .clone_from(&undo.original_word);
                self.sessions[idx].en_token_tainted = false;
                return EngineResponse {
                    handled: true,
                    committed_text: undo.original_word.clone(),
                    replace_prev_chars: undo.emitted_chars,
                    toast_override: format!("已撤回 → {}", undo.original_word),
                    ..base_unhandled
                };
            }
            self.sessions[idx].en_word_buffer.pop();
            if self.sessions[idx].en_word_buffer.is_empty() {
                self.sessions[idx].en_token_tainted = false;
            }
            self.sessions[idx].pop_left_context_chars(1);
            return base_unhandled;
        }

        // 2. Navigation / special keys clear token tracking and stale left_context.
        if ch == 0 {
            if event.virtual_key() == VirtualKey::Return {
                let typed_word = std::mem::take(&mut self.sessions[idx].en_word_buffer);
                let was_tainted =
                    std::mem::replace(&mut self.sessions[idx].en_token_tainted, false);
                if !was_tainted && !typed_word.is_empty() {
                    self.learn_inline_english_word(idx, &typed_word, now_epoch_secs);
                }
                self.sessions[idx].record_emitted_text("\n");
            } else if matches!(
                event.virtual_key(),
                VirtualKey::Left
                    | VirtualKey::Right
                    | VirtualKey::Up
                    | VirtualKey::Down
                    | VirtualKey::PageUp
                    | VirtualKey::PageDown
                    | VirtualKey::Other(0x73 | 0x77)
            ) {
                self.sessions[idx].left_context.clear();
                self.sessions[idx].last_committed_char = None;
            }
            self.sessions[idx].clear_en_tracking();
            return base_unhandled;
        }

        // 3. Alphabetic characters accumulate silently into `en_word_buffer` (`handled = false`).
        if ch.is_ascii_alphabetic() {
            self.sessions[idx].en_last_autocorrect = None;
            let prev_ch = self.sessions[idx].left_context.chars().last();
            if self.sessions[idx].en_word_buffer.is_empty()
                && !self.sessions[idx].en_token_tainted
                && prev_ch.is_some_and(|c| {
                    c.is_ascii_digit()
                        || matches!(
                            c,
                            '/' | '.' | '@' | ':' | '_' | '-' | '~' | '$' | '#' | '\\'
                        )
                })
            {
                self.sessions[idx].en_token_tainted = true;
            }
            if !self.sessions[idx].en_token_tainted {
                if self.sessions[idx].en_word_buffer.len() < 24 {
                    self.sessions[idx].en_word_buffer.push(char::from(ch));
                } else {
                    self.sessions[idx].en_word_buffer.clear();
                    self.sessions[idx].en_token_tainted = true;
                }
            }
            if self.config.pangu_spacing && prev_ch.is_some_and(is_cjk_hanzi) {
                let spaced = format!(" {}", char::from(ch));
                self.sessions[idx].record_emitted_text(&spaced);
                return EngineResponse {
                    handled: true,
                    committed_text: spaced,
                    ..base_unhandled
                };
            }
            self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
            return base_unhandled;
        }

        // 4. Word-boundary delimiters (`Space` or sentence punctuation) trigger spelling check and
        //    cross-modal personal English entity learning (non-secure, untainted tokens only).
        if matches!(ch, b' ' | b',' | b'.' | b'!' | b'?' | b';' | b':') {
            self.sessions[idx].en_last_autocorrect = None;
            let typed_word = std::mem::take(&mut self.sessions[idx].en_word_buffer);
            let was_tainted = std::mem::replace(&mut self.sessions[idx].en_token_tainted, false);
            if !was_tainted
                && let Some(auto_resp) =
                    self.try_autocorrect_inline_english(idx, &typed_word, char::from(ch))
            {
                return auto_resp;
            }
            if !was_tainted && !typed_word.is_empty() {
                self.learn_inline_english_word(idx, &typed_word, now_epoch_secs);
            }
            self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
            return base_unhandled;
        }

        // 5. Digits, underscores, slashes, hyphens, apostrophes (`don't`) taint the current token.
        self.sessions[idx].en_last_autocorrect = None;
        self.sessions[idx].en_word_buffer.clear();
        self.sessions[idx].en_token_tainted = true;
        if self.config.pangu_spacing
            && ch.is_ascii_digit()
            && self.sessions[idx]
                .left_context
                .chars()
                .last()
                .is_some_and(is_cjk_hanzi)
        {
            let spaced = format!(" {}", char::from(ch));
            self.sessions[idx].record_emitted_text(&spaced);
            return EngineResponse {
                handled: true,
                committed_text: spaced,
                ..base_unhandled
            };
        }
        if ch.is_ascii_graphic() {
            self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
        }
        base_unhandled
    }

    /// Learns high-information technical/proper English words typed in inline English mode
    /// (`Synapse`, `Capsid`, `Fluor`, `Cilia`, `ligand`, `Kubernetes`, `Chronos`) into persistent
    /// `user_store` and RAM-only `live_context_entities`, and detects post-voice English phonetic
    /// repairs (`cineapps`/`Cinaps` -> `Synapse`, `Phlour`/`Flare` -> `Fluor`) within 60 seconds.
    fn learn_inline_english_word(&mut self, idx: usize, typed_word: &str, now_epoch_secs: u64) {
        let trimmed = typed_word.trim();
        if !(3..=24).contains(&trimmed.len()) || !trimmed.bytes().all(|b| b.is_ascii_alphabetic()) {
            return;
        }
        if !voice_bridge::is_high_information_entity(&self.lexicon, trimmed) {
            return;
        }
        let Some(reading) = voice_bridge::derive_entity_reading(trimmed) else {
            return;
        };
        let app_id = self.sessions[idx].app_bundle_id.clone();
        self.user_store
            .record_commit(&reading, trimmed, &app_id, now_epoch_secs);
        let _ = self.promote_live_entity(trimmed);

        if let Some((voice_text, voice_ts)) = self.sessions[idx].last_voice_commit.clone()
            && now_epoch_secs.saturating_sub(voice_ts) <= 60
            && let Some(wrong_span) = find_phonetic_repair_span(&voice_text, trimmed)
        {
            if let Some(wrong_reading) = voice_bridge::derive_entity_reading(&wrong_span) {
                self.user_store
                    .demote_or_purge_misrecognition(&wrong_reading, &wrong_span);
            }
            self.user_store
                .record_commit(&reading, trimmed, &app_id, now_epoch_secs);
            self.user_store
                .record_commit(&reading, trimmed, &app_id, now_epoch_secs);
            self.user_store
                .record_negative_feedback(&reading, &wrong_span, trimmed);
            let now_ms = now_epoch_secs.saturating_mul(1000);
            let last_voice_log_id = self.sessions[idx].last_voice_log_id;
            self.user_store.record_timeline_event(
                now_ms,
                "keyboard_repair",
                &app_id,
                trimmed,
                &wrong_span,
                trimmed,
                last_voice_log_id,
            );
        }
    }

    fn try_autocorrect_inline_english(
        &mut self,
        idx: usize,
        typed_word: &str,
        delim: char,
    ) -> Option<EngineResponse> {
        if !self.config.english_auto_correct || !(3..=18).contains(&typed_word.len()) {
            return None;
        }
        let app_id = &self.sessions[idx].app_bundle_id;
        if is_terminal_app(app_id) {
            return None;
        }
        let is_ide = UserStore::is_developer_app(app_id);
        if is_ide && typed_word.len() < 5 {
            return None;
        }
        // Exempt camelCase (`useEffect`, `iPhone`) and ALLCAPS (`HTTP`, `NASA`, `PR`).
        if typed_word[1..].bytes().any(|b| b.is_ascii_uppercase())
            || (typed_word.len() >= 2 && typed_word.bytes().all(|b| b.is_ascii_uppercase()))
        {
            return None;
        }

        let lower = typed_word.to_ascii_lowercase();
        if self.sessions[idx].en_suppressed_words.contains(&lower)
            || self.lexicon.is_known_valid_english(&lower)
        {
            return None;
        }
        if self
            .lexicon
            .complete_english_prefix(&lower, 1)
            .into_iter()
            .any(|c| c.is_tech_term && c.surface.len() <= lower.len() + 2)
        {
            return None;
        }

        let (best, _, edit_kind) = self
            .lexicon
            .correct_english_word(&lower, 1)
            .into_iter()
            .next()?;
        if is_ide
            && (best.log_prob < -3.90
                || (edit_kind == EnglishEditKind::NeighborOrVowelSub && typed_word.len() < 6))
        {
            return None;
        }

        let best_lower = best.surface.to_ascii_lowercase();
        let corrected = if delim == '.' && typed_word == lower {
            best_lower
        } else if best.surface != best_lower {
            best.surface
        } else if typed_word.as_bytes()[0].is_ascii_uppercase() {
            let mut chars = best.surface.chars();
            let first = chars.next()?.to_ascii_uppercase();
            format!("{first}{}", chars.as_str())
        } else {
            best.surface
        };
        if corrected == typed_word {
            return None;
        }

        let replace_len = typed_word.chars().count();
        self.sessions[idx].pop_left_context_chars(replace_len);
        let committed = format!("{corrected}{delim}");
        let emitted_chars = committed.chars().count();
        self.sessions[idx].record_emitted_text(&committed);
        self.sessions[idx].en_last_autocorrect = Some(EnAutoCorrectUndo {
            original_word: typed_word.to_string(),
            emitted_chars,
        });

        Some(EngineResponse {
            handled: true,
            committed_text: committed,
            inline_english_mode: true,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            replace_prev_chars: replace_len,
            toast_override: format!("{typed_word} → {corrected}"),
            generation_id: self.sessions[idx].generation_id,
            ..EngineResponse::default()
        })
    }

    fn touch_session(&mut self, session_id: u64) -> Option<usize> {
        let pos = self.sessions.iter().position(|s| s.id == session_id)?;
        if pos + 1 != self.sessions.len()
            && let Some(sess) = self.sessions.remove(pos)
        {
            self.sessions.push_back(sess);
            return Some(self.sessions.len() - 1);
        }
        Some(pos)
    }
}

fn is_cjk_hanzi(c: char) -> bool {
    ('\u{4E00}'..='\u{9FA5}').contains(&c)
}

/// Returns `true` when `lower_raw` ends with an incomplete `1..=5` letter Pinyin syllable prefix
/// (such as `"zho"`, `"zhon"`, `"jintia"`, `"zhongg"`, `"xua"`, `"qion"`, `"nia"`) immediately
/// following either the start of input or a canonically segmentable prefix.
#[cfg(any(feature = "neural-mlx", test))]
fn has_incomplete_syllable_tail(lower_raw: &str) -> bool {
    let n = lower_raw.len();
    if n == 0 || !lower_raw.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    let max_tail = n.min(5);
    for tail_len in 1..=max_tail {
        let split = n - tail_len;
        let tail = &lower_raw[split..];
        if !chime_phonetics::is_proper_syllable_prefix(tail) {
            continue;
        }
        if split == 0 || chime_phonetics::can_segment_exact(&lower_raw[..split]) {
            return true;
        }
    }
    false
}

fn is_terminal_app(app_bundle_id: &str) -> bool {
    let lower = app_bundle_id.to_ascii_lowercase();
    [
        "ghostty",
        "terminal",
        "iterm",
        "warp",
        "alacritty",
        "kitty",
        "wezterm",
        "hyper",
    ]
    .iter()
    .any(|pat| lower.contains(pat))
}

#[cfg(feature = "neural-mlx")]
enum RouteADispatch {
    Sync(Vec<Candidate>),
    PendingAsync,
    SkipMidSyllable,
    NotEligible,
}

#[cfg(feature = "neural-mlx")]
#[derive(Debug)]
struct MidpointPrefixAdapter {
    worker: AsyncRerankHandle,
}

#[cfg(feature = "neural-mlx")]
impl chime_decoder::NeuralReranker for MidpointPrefixAdapter {
    fn supports_final_rerank(&self) -> bool {
        false
    }

    fn score_batch(
        &self,
        _left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        vec![0.0; candidates.len()]
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        // Never stall Stage-1 on the UI thread when the dedicated Metal GPU worker is already
        // executing a previous Route-A beam search or rerank!
        if self.worker.is_busy() {
            return vec![0.0; candidates.len()];
        }
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.worker.score_sync_mode_with_timeout(
            left_context,
            app_bundle_id,
            &texts,
            true,
            Some(Duration::from_millis(5)),
        )
    }
}

fn apply_boundary_pangu_spacing(left_context: &str, committed: &str, enabled: bool) -> String {
    if !enabled || left_context.is_empty() || committed.is_empty() {
        return committed.to_string();
    }
    let Some(prev_ch) = left_context.chars().last() else {
        return committed.to_string();
    };
    let Some(first_ch) = committed.chars().next() else {
        return committed.to_string();
    };
    let needs_space = (is_cjk_hanzi(prev_ch) && first_ch.is_ascii_alphanumeric())
        || (prev_ch.is_ascii_alphanumeric() && is_cjk_hanzi(first_ch));
    if needs_space {
        let mut out = String::with_capacity(committed.len() + 1);
        out.push(' ');
        out.push_str(committed);
        out
    } else {
        committed.to_string()
    }
}

/// Removes every `MatchKind::Completion` (untyped future characters) from `cands` and returns the
/// highest-scoring completion (if any) for exclusive `Tab`-key triggering.
fn extract_tab_only_completion(cands: &mut Vec<Candidate>) -> Option<Candidate> {
    let mut best: Option<Candidate> = None;
    let mut i = 0;
    while i < cands.len() {
        if cands[i].kind == MatchKind::Completion {
            let comp = cands.remove(i);
            if best.as_ref().is_none_or(|b| comp.score > b.score) {
                best = Some(comp);
            }
        } else {
            i += 1;
        }
    }
    best
}

#[cfg(test)]
mod tests;
