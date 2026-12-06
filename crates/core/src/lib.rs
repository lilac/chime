//! Chime IME core session state machine, bounded LRU session pool, smart Chinese punctuation,
//! step-by-step partial selection, candidate paging, `Tab` typo rollback, and Stage-2 async
//! reranking.

#![forbid(unsafe_code)]

pub mod config;
pub mod datetime;
pub mod emoji;
pub mod key;
pub mod personalize;
pub mod punctuation;
pub mod sanitize;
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
use chime_neural::{
    AsyncRerankHandle, LoraMountSpec, RerankJob, RouteADecodeRequest, ScoringMode, Tier2Config,
};
#[cfg(feature = "neural-mlx")]
use chime_phonetics::shuangpin::shuangpin_initial_mask;
use chime_phonetics::{ShuangpinScheme, format_segmented_preedit};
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
    personalize::{
        ImePackManifest, InstalledImePack, PackBuildOptions, PersonalizeError, TrainingRecord,
        build_colab_training_jsonl, build_imepack_dir, build_imepack_v2, discover_installed_packs,
        install_imepack_dir,
    },
    punctuation::PunctuationState,
    sanitize::{SanitizeReport, sanitize_corpus_text},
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
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            recent_entities: VecDeque::with_capacity(64),
            live_context_entities: VecDeque::with_capacity(64),
            app_rolling_context: HashMap::new(),
            app_discourse_history: HashMap::new(),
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
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            recent_entities: VecDeque::with_capacity(64),
            live_context_entities: VecDeque::with_capacity(64),
            app_rolling_context: HashMap::new(),
            app_discourse_history: HashMap::new(),
        };
        engine.reload_assets();
        Ok(engine)
    }

    /// Hot-reloads `config.toml`, mounted `.imedict` dictionaries, `.imepack` cartridges,
    /// `macOS` text replacements, and Stage-2 neural model + `Multi-LoRA` sidecar adapters!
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
                if let Some(n_dir) = chosen_neural
                    && let Ok(worker) =
                        AsyncRerankHandle::spawn_from_dir_with_loras(&n_dir, lora_specs)
                {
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
                } else {
                    self.decoder.set_reranker(None);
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
        let _ = worker.configure_tier2(target_dir.as_deref(), t2_cfg);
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
    pub fn ingest_live_context_text_for_app(&mut self, raw_text: &str, app_bundle_id: &str) -> usize {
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
            // Route A (`BI-12L` constrained neural beam) is the authoritative semantic decoder;
            // Stage-1 Frame-0 is only an instant 0.3 ms placeholder while Route A completes.
            // Never freeze Slot #1 to a Stage-1 placeholder inside a normal neural decode budget
            // (`max(freeze_ms, 350 ms)`), and NEVER freeze onto a `TypoCorrected` Stage-1 guess
            // when neural decoding found an exact semantic match.
            self.sessions[pos].pending_route_a_gen = None;
            let route_a_freeze_ms = if displayed
                .first()
                .is_some_and(|c| c.kind == MatchKind::TypoCorrected)
            {
                u64::MAX
            } else {
                freeze_ms.max(350)
            };
            self.sessions[pos].all_candidates = apply_anti_jitter_freeze_window(
                &displayed,
                merged,
                ra.elapsed_ms,
                route_a_freeze_ms,
            );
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
                    // stale trailing CJK never injects a stray Pangu space after English/whitespace.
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
        let app_id = &self.sessions[idx].app_bundle_id;
        let mut effective_left = self.sessions[idx].left_context.clone();
        if effective_left.trim().is_empty()
            && !app_id.is_empty()
            && let Some((rolling, ts)) = self.app_rolling_context.get(app_id)
            && Instant::now().saturating_duration_since(*ts) < Duration::from_mins(20)
        {
            // Feed at most the last 128 chars of this app's unified keyboard+voice rolling history
            // (preserving `\n` turn boundaries so a previous submitted command never glues directly
            // onto a brand-new sentence).
            let char_cnt = rolling.chars().count();
            if char_cnt > 128 {
                let tail: String = rolling.chars().skip(char_cnt - 128).collect();
                effective_left.push_str(&tail);
            } else {
                effective_left.push_str(rolling);
            }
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
                &raw_clone,
                now_epoch_secs,
                burst_coalesce_ms,
                need_cache_checkpoint,
                &cands,
            ) {
                RouteADispatch::Sync(route_a_cands) => {
                    cands = route_a_cands;
                }
                RouteADispatch::PendingAsync => {
                    // Frame-0 fast return: render Stage-1 immediately without blocking the macOS
                    // main thread; record `pending_route_a_gen` so Space/punctuation commit can
                    // flush any coalescing decode cleanly instead of falling back to Stage-1.
                    self.sessions[idx].pending_route_a_gen = Some(self.sessions[idx].generation_id);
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

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn dispatch_route_a(
        &self,
        worker: &AsyncRerankHandle,
        session_id: u64,
        generation_id: u64,
        app_bundle_id: &str,
        effective_left: &str,
        raw_clone: &str,
        now_epoch_secs: u64,
        burst_coalesce_ms: u64,
        need_cache_checkpoint: bool,
        stage1_cands: &[Candidate],
    ) -> RouteADispatch {
        if !worker.has_constrained_decoder() || raw_clone.is_empty() {
            return RouteADispatch::NotEligible;
        }
        if (self.config.uppercase_triggers_english
            && raw_clone.bytes().any(|b| b.is_ascii_uppercase()))
            || raw_clone
                .bytes()
                .any(|b| b.is_ascii_digit() || matches!(b, b'.' | b'/' | b'_' | b'-'))
        {
            return RouteADispatch::NotEligible;
        }

        let lower_raw = raw_clone.to_ascii_lowercase();
        let has_left_ctx = !effective_left.trim().is_empty();
        let is_single_syl = self.config.scheme == ShuangpinScheme::Full
            && !raw_clone.contains('\'')
            && chime_phonetics::is_valid_syllable(&lower_raw);
        let is_single_syl_ctx = has_left_ctx && is_single_syl;

        // A lone consonant letter (`w`, `n`, `j`, `s`, ...) cannot form a valid Chinese syllable;
        // Stage-1 serves instant 1-letter candidates in <0.3ms with zero MLX CPU/GPU work.
        if raw_clone.len() == 1 && !is_single_syl {
            worker.cancel_in_flight_route_a();
            return RouteADispatch::SkipMidSyllable;
        }

        let mut extra_stage1_candidates: Vec<(String, f32, bool)> = Vec::new();
        let mut has_stage1_exact = false;
        let bm_cfg = chime_neural::BeamSearchConfig::default();
        for lc in stage1_cands {
            if lc.consumed_bytes == raw_clone.len()
                && matches!(
                    lc.kind,
                    MatchKind::Exact
                        | MatchKind::Fuzzy
                        | MatchKind::TypoCorrected
                        | MatchKind::Abbreviation
                )
            {
                let (chan_cost, is_exact) = match lc.kind {
                    MatchKind::Exact => {
                        has_stage1_exact = true;
                        (0.0, true)
                    }
                    MatchKind::Fuzzy => (-(self.config.fuzzy.fuzzy_penalty + 0.85), false),
                    MatchKind::Abbreviation => (-1.35, false),
                    _ => (bm_cfg.swap_channel_cost, false),
                };
                if raw_clone.len() >= 2
                    && !is_single_syl
                    && extra_stage1_candidates.len() < 8
                    && !extra_stage1_candidates
                        .iter()
                        .any(|(t, _, _)| t == &lc.text)
                {
                    extra_stage1_candidates.push((lc.text.clone(), chan_cost, is_exact));
                }
            }
        }

        // While the user is mid-syllable (`zhejiged`, `zhongg`, `shangyib`, `wozijix`), the
        // trailing lone consonant (including `n`/`g`/`r` when it cannot extend the preceding
        // syllable) cannot finish a syllable and will be superseded in ~40ms by the next vowel.
        // Skipping doomed GPU dispatch keeps Stage-1 at < 0.3ms, prevents wasting Metal GPU/CPU
        // cycles on bogus multi-pass typo rescues, and preserves `RouteABeamCache` hot!
        let last_b = lower_raw.as_bytes().last().copied().unwrap_or(0);
        let is_exact_canonical = chime_phonetics::can_segment_exact(&lower_raw);
        let is_known_en = self.lexicon.is_known_valid_english(&lower_raw);
        let is_mid_syllable_partial = self.config.scheme == ShuangpinScheme::Full
            && raw_clone.len() >= 4
            && !has_stage1_exact
            && !is_exact_canonical
            && !is_known_en
            && !matches!(last_b, b'a' | b'e' | b'i' | b'o' | b'u' | b'v');
        let prev_is_canonical = is_mid_syllable_partial
            && (chime_phonetics::can_segment_exact(&lower_raw[..lower_raw.len() - 1])
                || (lower_raw.len() >= 5
                    && matches!(&lower_raw[lower_raw.len() - 2..], "zh" | "ch" | "sh")
                    && chime_phonetics::can_segment_exact(&lower_raw[..lower_raw.len() - 2])));
        if prev_is_canonical {
            worker.cancel_in_flight_route_a();
            return RouteADispatch::SkipMidSyllable;
        }

        // Incomplete multi-letter syllable prefix (`zho`, `zhon`, `jintia`, `xua`, `qion`, `nia`)
        // that is NOT a pure consonant abbreviation (`wsm`, `srf`) and NOT a known English word:
        // defer with a 110 ms coalesce window instead of launching immediate multi-pass swap/typo
        // rescues! During continuous typing the next key supersedes it with ZERO CPU/GPU work,
        // while pausing on a genuine typo or half-jianpin still receives full Route A rescue.
        let is_pure_consonant_skel = (2..=6).contains(&lower_raw.len())
            && lower_raw
                .bytes()
                .all(|b| b.is_ascii_lowercase() && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u'));
        let is_incomplete_tail = self.config.scheme == ShuangpinScheme::Full
            && !has_stage1_exact
            && !is_exact_canonical
            && !is_known_en
            && !is_pure_consonant_skel
            && has_incomplete_syllable_tail(&lower_raw);

        // Never block the main thread waiting on an already-busy Metal GPU worker or during
        // continuous typing; adapt the coalesce window to the user's measured typing cadence
        // (`1.30 * ema_key_gap_ms`, clamped to `95..=215 ms`) so both fast (~105 ms/key) and
        // medium (~165 ms/key) typists on fanless M1/M2 Airs incur ZERO wasted MLX/GPU passes
        // mid-sentence, while a ~22-byte canonical checkpoint keeps `RouteABeamCache` hot!
        let (sync_budget, coalesce) = if is_incomplete_tail {
            (
                Duration::ZERO,
                Duration::from_millis(burst_coalesce_ms.max(150)),
            )
        } else if need_cache_checkpoint && !worker.is_busy() {
            (Duration::ZERO, Duration::ZERO)
        } else if is_mid_syllable_partial || burst_coalesce_ms > 0 || worker.is_busy() {
            let ms = if burst_coalesce_ms > 0 {
                burst_coalesce_ms
            } else if raw_clone.len() >= 10 {
                150
            } else {
                115
            };
            (Duration::ZERO, Duration::from_millis(ms))
        } else if raw_clone.len() >= 6 {
            (Duration::from_millis(5), Duration::ZERO)
        } else {
            (Duration::from_millis(10), Duration::ZERO)
        };

        let req = RouteADecodeRequest {
            app_bundle_id: app_bundle_id.to_string(),
            left_context: effective_left.to_string(),
            raw_input: raw_clone.to_string(),
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            scoring_mode: if is_single_syl_ctx {
                ScoringMode::OpenContextual
            } else {
                ScoringMode::ClosedSentence
            },
            beam_width: if worker.config().num_hidden_layers >= 20 || raw_clone.len() > 32 {
                4
            } else {
                6
            },
            extra_stage1_candidates,
            session_entities: self.active_session_entities(),
            dynamic_entities: self.active_dynamic_entities(
                &lower_raw,
                app_bundle_id,
                now_epoch_secs,
            ),
        };
        let Some(ncands) = worker.decode_route_a_timed_or_async_with_coalesce(
            session_id,
            generation_id,
            req,
            sync_budget,
            coalesce,
        ) else {
            return RouteADispatch::PendingAsync;
        };
        if ncands.is_empty() {
            return RouteADispatch::NotEligible;
        }
        RouteADispatch::Sync(self.merge_route_a_candidates(
            app_bundle_id,
            effective_left,
            raw_clone,
            now_epoch_secs,
            stage1_cands,
            ncands,
        ))
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments)]
    fn is_single_syllable_query(&self, lower_raw: &str) -> bool {
        if lower_raw.contains('\'') {
            return false;
        }
        if self.config.scheme == ShuangpinScheme::Full {
            self.config.fuzzy.lookup_exact(lower_raw).is_some()
        } else {
            lower_raw.len() == 2
                && !chime_phonetics::expand_shuangpin_pair(
                    self.config.scheme,
                    lower_raw.as_bytes()[0],
                    lower_raw.as_bytes()[1],
                )
                .is_empty()
        }
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_lines)]
    fn merge_route_a_candidates(
        &self,
        app_bundle_id: &str,
        effective_left: &str,
        raw_clone: &str,
        now_epoch_secs: u64,
        stage1_cands: &[Candidate],
        ncands: Vec<chime_neural::NeuralBeamCandidate>,
    ) -> Vec<Candidate> {
        let lower_raw = raw_clone.to_ascii_lowercase();
        let is_single_syl_ctx = !effective_left.trim().is_empty()
            && self.config.scheme == ShuangpinScheme::Full
            && !raw_clone.contains('\'')
            && chime_phonetics::is_valid_syllable(&lower_raw);

        let lead_full_count = stage1_cands
            .iter()
            .take_while(|c| {
                c.consumed_bytes == raw_clone.len()
                    && !(c.kind == MatchKind::CodeSwitch && c.text == raw_clone)
            })
            .count();

        let mut stage1_full: Vec<Candidate> = Vec::new();
        let mut stage1_completions: Vec<Candidate> = Vec::new();
        let mut middle_partial: Vec<Candidate> = Vec::new();
        let mut raw_fallback: Vec<Candidate> = Vec::new();
        for cand in stage1_cands {
            if cand.consumed_bytes == raw_clone.len() {
                if cand.kind == MatchKind::CodeSwitch && cand.text == raw_clone {
                    raw_fallback.push(cand.clone());
                } else if cand.kind == MatchKind::Completion {
                    stage1_completions.push(cand.clone());
                } else {
                    stage1_full.push(cand.clone());
                }
            } else {
                middle_partial.push(cand.clone());
            }
        }

        let mut merged_full: Vec<Candidate> = Vec::with_capacity(ncands.len() + stage1_full.len());
        let mut min_neural_score = f32::INFINITY;
        // An omitted final (including inside the sentence) is not a spelling correction.
        let abbreviated = self.config.scheme != ShuangpinScheme::Full
            && shuangpin_initial_mask(self.config.scheme, lower_raw.as_bytes()).contains(&true);
        for nc in ncands {
            let habit_bonus = if nc.is_exact && nc.text.chars().count() >= 2 {
                self.user_store
                    .score_boost(&lower_raw, &nc.text, app_bundle_id, now_epoch_secs)
                    .clamp(-0.55, 0.85)
            } else {
                0.0
            };
            let final_score = nc.score + habit_bonus;
            min_neural_score = min_neural_score.min(final_score);
            merged_full.push(Candidate {
                text: nc.text,
                score: final_score,
                consumed_bytes: raw_clone.len(),
                kind: if nc.is_exact {
                    MatchKind::Exact
                } else if abbreviated {
                    MatchKind::Abbreviation
                } else {
                    MatchKind::TypoCorrected
                },
            });
        }
        merged_full.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Append remaining Stage-1 full-span candidates (e.g. full 5x5 single-char homophone grid
        // or secondary dictionary words) strictly below the Route A neural frontier so no rare
        // character or fallback word is ever unreachable!
        let tail_base = if min_neural_score.is_finite() {
            min_neural_score - 1.0
        } else {
            -100.0
        };
        let mut merged_seen: std::collections::HashSet<String> =
            merged_full.iter().map(|c| c.text.clone()).collect();
        let mut tail_step = 0.0_f32;
        for s1 in stage1_full {
            if merged_seen.insert(s1.text.clone()) {
                tail_step += 0.01;
                merged_full.push(Candidate {
                    text: s1.text,
                    score: tail_base - tail_step,
                    consumed_bytes: s1.consumed_bytes,
                    kind: s1.kind,
                });
            }
        }

        // Never re-inject `MatchKind::Completion` (`stage1_completions`) into the numbered
        // candidate bar — completions live strictly in `sess.tab_completion` for Tab-only commit!
        let _ = stage1_completions;
        let _ = is_single_syl_ctx;

        let is_single_syl_input = self.is_single_syllable_query(&lower_raw);

        let keep_full = if middle_partial.is_empty() || is_single_syl_input {
            merged_full.len()
        } else {
            // Preserve the #2 full-span neural candidate whenever `BI-12L` reports a genuinely
            // tight exact runner-up (e.g. `我再来写一些字` vs `我再来写一些自`), so users can pick
            // it directly with `2` instead of committing + backspacing the trailing character.
            let tight_runner_up = merged_full.len() >= 2
                && merged_full[0].kind == MatchKind::Exact
                && merged_full[1].kind == MatchKind::Exact
                && (merged_full[0].score - merged_full[1].score) <= 2.25;
            let min_keep = if tight_runner_up { 2 } else { 1 };
            lead_full_count.max(min_keep).min(merged_full.len())
        };
        let mut overflow = if merged_full.len() > keep_full {
            merged_full.split_off(keep_full)
        } else {
            Vec::new()
        };
        overflow.truncate(24);
        merged_full.extend(middle_partial);
        merged_full.extend(overflow);
        merged_full.extend(raw_fallback);
        merged_full
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn rerank_candidates_with_budget(
        worker: &AsyncRerankHandle,
        session_id: u64,
        generation_id: u64,
        app_bundle_id: String,
        effective_left: String,
        raw_clone: &str,
        mut cands: Vec<Candidate>,
    ) -> Vec<Candidate> {
        let has_left_ctx = !effective_left.trim().is_empty();
        let lead_full_count = cands
            .iter()
            .take_while(|c| {
                c.consumed_bytes == raw_clone.len()
                    && !(c.kind == MatchKind::CodeSwitch && c.text == raw_clone)
            })
            .count();

        // OOV stepwise mode (`玉` + `guigou`): `lead_full_count <= 1` on a short/fragmented query
        // (NOT a coherent long sentence `>= 5` chars whose #2..#5 intentionally show prefix words),
        // followed by leading single-character candidates (`consumed_bytes < raw_clone.len()`).
        // Contextually rerank the top 16 leading single chars in `OpenContextual` mode so `桂`
        // jumps to the top!
        let is_long_sentence_lead = cands
            .first()
            .is_some_and(|c| c.consumed_bytes == raw_clone.len() && c.text.chars().count() >= 5);
        if has_left_ctx && lead_full_count <= 1 && !is_long_sentence_lead {
            let sc_indices: Vec<usize> = cands
                .iter()
                .enumerate()
                .skip(lead_full_count)
                .filter(|(_, c)| c.consumed_bytes < raw_clone.len() && c.text.chars().count() == 1)
                .take(16)
                .map(|(i, _)| i)
                .collect();
            if sc_indices.len() >= 2 {
                let sc_texts: Vec<String> =
                    sc_indices.iter().map(|&i| cands[i].text.clone()).collect();
                let job = RerankJob {
                    session_id,
                    generation_id,
                    app_bundle_id,
                    left_context: effective_left,
                    candidate_texts: sc_texts,
                    scoring_mode: ScoringMode::OpenContextual,
                    dispatched_at: Instant::now(),
                };
                if let Some(bonuses) = worker.submit_with_budget(job, Duration::from_millis(25)) {
                    let mut reranked: Vec<Candidate> = sc_indices
                        .iter()
                        .zip(bonuses)
                        .map(|(&idx, bonus)| {
                            let mut c = cands[idx].clone();
                            c.score += bonus;
                            c
                        })
                        .collect();
                    reranked.sort_by(|a, b| {
                        let a_exact = u8::from(a.kind == MatchKind::Exact);
                        let b_exact = u8::from(b.kind == MatchKind::Exact);
                        b_exact
                            .cmp(&a_exact)
                            .then_with(|| b.score.total_cmp(&a.score))
                    });
                    for (&idx, updated) in sc_indices.iter().zip(reranked) {
                        cands[idx] = updated;
                    }
                }
                return cands;
            }
        }

        // Partition `cands` into ALL full-span non-raw candidates (leading + trailing overflow
        // from Stage-1) vs. middle partial/prefix candidates and raw fallback. Reranking the full
        // pool BEFORE re-applying `keep_full = lead_full_count` gives `Chime.app` 100% parity with
        // synchronous `LatticeDecoder` so candidates ranked #7..#22 by Stage-1 (e.g. `上一版`,
        // `我自己写一页纸`) can rise straight to #1!
        let mut all_full: Vec<Candidate> = Vec::new();
        let mut middle_partial: Vec<Candidate> = Vec::new();
        let mut raw_fallback: Vec<Candidate> = Vec::new();
        for cand in cands {
            if cand.consumed_bytes == raw_clone.len() {
                if cand.kind == MatchKind::CodeSwitch && cand.text == raw_clone {
                    raw_fallback.push(cand);
                } else {
                    all_full.push(cand);
                }
            } else {
                middle_partial.push(cand);
            }
        }

        let is_single_syl_query = all_full
            .iter()
            .any(|c| c.kind == MatchKind::Exact && c.text.chars().count() == 1);
        let is_single_syl_ctx = has_left_ctx && middle_partial.is_empty() && is_single_syl_query;

        let reassemble = |mut full: Vec<Candidate>,
                          middle: Vec<Candidate>,
                          raw: Vec<Candidate>|
         -> Vec<Candidate> {
            let keep_full = if middle.is_empty() || is_single_syl_query {
                full.len()
            } else {
                lead_full_count.max(1).min(full.len())
            };
            let mut overflow = if full.len() > keep_full {
                full.split_off(keep_full)
            } else {
                Vec::new()
            };
            overflow.truncate(24);
            full.extend(middle);
            full.extend(overflow);
            full.extend(raw);
            full
        };

        let best_non_comp = all_full
            .iter()
            .find(|c| c.kind != MatchKind::Completion)
            .map_or(f32::NEG_INFINITY, |c| c.score);
        let score_margin = if is_single_syl_ctx { 8.5 } else { 6.8 };
        let batch_cap = if is_single_syl_ctx { 20 } else { 22 };
        let scored_indices: Vec<usize> = all_full
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                (is_single_syl_ctx || c.kind != MatchKind::Completion)
                    && c.score >= best_non_comp - score_margin
            })
            .take(batch_cap)
            .map(|(i, _)| i)
            .collect();
        if scored_indices.len() < 2 {
            return reassemble(all_full, middle_partial, raw_fallback);
        }
        let full_texts: Vec<String> = scored_indices
            .iter()
            .map(|&i| all_full[i].text.clone())
            .collect();
        let has_fem_cue = effective_left.chars().any(|c| {
            matches!(
                c,
                '她' | '女'
                    | '妈'
                    | '姐'
                    | '妹'
                    | '姑'
                    | '娘'
                    | '妻'
                    | '婆'
                    | '姨'
                    | '嫂'
                    | '妇'
                    | '母'
                    | '护'
                    | '闺'
                    | '它'
                    | '猫'
                    | '狗'
            )
        });
        let job = RerankJob {
            session_id,
            generation_id,
            app_bundle_id,
            left_context: effective_left,
            candidate_texts: full_texts,
            scoring_mode: if is_single_syl_ctx {
                ScoringMode::OpenContextual
            } else {
                ScoringMode::ClosedSentence
            },
            dispatched_at: Instant::now(),
        };
        let Some(bonuses) = worker.submit_with_budget(job, Duration::from_millis(35)) else {
            return reassemble(all_full, middle_partial, raw_fallback);
        };
        let env_before = scored_indices
            .iter()
            .map(|&i| all_full[i].score)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_bonus = bonuses.iter().copied().fold(0.0_f32, f32::min);
        let mut scored_mask = vec![false; all_full.len()];
        let mut env_after = f32::NEG_INFINITY;
        for (&idx, &bonus) in scored_indices.iter().zip(bonuses.iter()) {
            all_full[idx].score += bonus;
            env_after = env_after.max(all_full[idx].score);
            scored_mask[idx] = true;
        }
        let unscored_shift = (min_bonus - 0.40).min(-0.40);
        for (idx, cand) in all_full.iter_mut().enumerate() {
            if !scored_mask[idx] && (is_single_syl_ctx || cand.kind != MatchKind::Completion) {
                cand.score += unscored_shift;
            }
        }
        let drift = env_after - env_before;
        if drift.is_finite() {
            for cand in &mut all_full {
                if is_single_syl_ctx || cand.kind != MatchKind::Completion {
                    cand.score -= drift;
                }
            }
        }
        all_full.sort_by(|a, b| b.score.total_cmp(&a.score));
        if !has_fem_cue {
            chime_decoder::apply_unmarked_pronoun_symmetry(&mut all_full, raw_clone.len());
        }
        let _ = is_single_syl_ctx;
        reassemble(all_full, middle_partial, raw_fallback)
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
            && self.sessions[idx].pending_route_a_gen == Some(self.sessions[idx].generation_id)
            && self.sessions[idx]
                .last_recompute_at
                .is_some_and(|t| t.elapsed() <= Duration::from_millis(80))
        {
            self.sessions[idx].pending_route_a_gen = None;
            let session_id = self.sessions[idx].id;
            let generation_id = self.sessions[idx].generation_id;
            if let Some(ra) = self.async_reranker.as_ref().and_then(|worker| {
                worker.flush_and_wait_route_a(session_id, generation_id, Duration::from_millis(140))
            }) && !ra.candidates.is_empty()
            {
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
        if !is_ephemeral_dt {
            if global_idx > 0
                && let Some(top_rejected) = self.sessions[idx].all_candidates.first()
                && top_rejected.consumed_bytes == chosen.consumed_bytes
            {
                self.user_store.record_negative_feedback(
                    &tail_reading,
                    &top_rejected.text,
                    &chosen.text,
                );
                // 1-correction instant cross-modal promotion: when the user explicitly selects a
                // non-#1 high-information entity on keyboard, immediately promote it to the shared
                // live entity bus so BOTH Keyboard and Voice recall it on the very next turn
                // (`0 ms`).
                if voice_bridge::is_high_information_entity(&self.lexicon, &final_text) {
                    let _ = self.promote_live_entity(&final_text);
                }
            } else if let Some((prev_reading, prev_word)) = &self.sessions[idx].last_auto_committed
                && *prev_reading == full_keys
                && *prev_word != final_text
            {
                self.user_store
                    .record_negative_feedback(&full_keys, prev_word, &final_text);
                if voice_bridge::is_high_information_entity(&self.lexicon, &final_text) {
                    let _ = self.promote_live_entity(&final_text);
                }
            }

            self.user_store
                .record_commit(learn_key, &final_text, &app_id, now_epoch_secs);
        }

        // Implicit post-voice keyboard correction feedback: if within 60s of a voice commit the
        // user types a phonetically matching replacement word (`受精体` -> Backspace + `瘦金体`),
        // immediately elevate the corrected entity AND record the exact `(wrong -> right)` pair
        // on the unified millisecond input timeline for offline scoring & local adaptation.
        let now_ms = now_epoch_secs.saturating_mul(1000);
        let last_voice_log_id = self.sessions[idx].last_voice_log_id;
        if let Some((voice_text, voice_ts)) = self.sessions[idx].last_voice_commit.clone()
            && now_epoch_secs.saturating_sub(voice_ts) <= 60
            && let Some(wrong_span) = find_phonetic_repair_span(&voice_text, &final_text)
        {
            // 1-correction instant cross-modal promotion: purge the misrecognized span, boost
            // SQLite weight 3x, AND push into the shared live entity bus so the next voice
            // utterance recalls the exact fix at 0 ms!
            if let Some(wrong_reading) = voice_bridge::derive_entity_reading(&wrong_span) {
                self.user_store
                    .demote_or_purge_misrecognition(&wrong_reading, &wrong_span);
            }
            self.user_store
                .record_commit(learn_key, &final_text, &app_id, now_epoch_secs);
            self.user_store
                .record_commit(learn_key, &final_text, &app_id, now_epoch_secs);
            let _ = self.promote_live_entity(&final_text);
            self.user_store.record_timeline_event(
                now_ms,
                "keyboard_repair",
                &app_id,
                &final_text,
                &wrong_span,
                &final_text,
                last_voice_log_id,
            );
        } else if self.config.record_training_samples || self.config.voice.debug_mode {
            self.user_store.record_timeline_event(
                now_ms,
                "keyboard",
                &app_id,
                &final_text,
                "",
                "",
                0,
            );
        }

        // Online contextual bigram learning (`prev_word -> final_text`)!
        let prev_word = self.sessions[idx].last_committed_word.clone();
        if !prev_word.is_empty() {
            self.user_store
                .record_bigram(&prev_word, &final_text, now_epoch_secs);
        }
        self.sessions[idx]
            .last_committed_word
            .clone_from(&final_text);
        self.record_session_entity(&final_text);

        if self.config.record_training_samples {
            self.user_store.record_typing_sample(
                &TypingSample {
                    left_context: self.sessions[idx].left_context.clone(),
                    raw_keys: learn_key.clone(),
                    committed_surface: final_text.clone(),
                    app_bundle_id: app_id,
                },
                now_epoch_secs,
            );
        }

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
                out.push((key.clone(), surf.clone(), 3.00));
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
                    out.push((compact, ent, 2.60));
                }
            } else if raw_clean.len() >= 4
                && let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&ent, &overrides)
            {
                let compact: String = py_spaced.chars().filter(|c| !c.is_whitespace()).collect();
                if compact.len() >= 4 && raw_clean.contains(&compact) {
                    out.push((compact, ent, 2.80));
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

        EngineResponse {
            handled,
            committed_text,
            preedit_text,
            candidates: page_slice,
            highlighted_index,
            page_index,
            total_pages,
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
                let was_tainted = std::mem::replace(&mut self.sessions[idx].en_token_tainted, false);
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

        // 4. Word-boundary delimiters (`Space` or sentence punctuation) trigger spelling check
        //    and cross-modal personal English entity learning (non-secure, untainted tokens only).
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
mod tests {
    use super::*;
    use crate::voice_bridge::{
        generate_filler_deletion_proposals, is_high_information_entity,
        is_phonetic_repair_of_voice, strip_custom_voice_fillers,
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

        // 4. `一路 Tab` poetry completion (`tianshengwocai` -> `天生我材必有用` ->
        //    `，千金散尽还复来`)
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

        // 6. Verify single-char habit (`cheng -> 成`) does NOT poison `guochengzhong` (`过程中`),
        //    and idle Backspace (`0x33`) reverts mistaken auto-commits & pops `left_context`!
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
        assert_eq!(apply_boundary_pangu_spacing("hello", "world", true), "world");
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

        // 4. After `sync_surrounding_context("你好 ")` (space already present), typing English
        //    NEVER inserts a second space!
        engine.sync_surrounding_context(sid, "你好 ");
        let after_space = engine.process_key(sid, key(b'y', 0), 300);
        assert!(!after_space.handled);
        assert_eq!(after_space.committed_text, "");

        // 5. After `sync_surrounding_context("")` (empty field / start of line), typing English
        //    clears stale CJK and NEVER inserts a leading space!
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
    fn test_should_auto_correct_inline_english_preserve_case_exempt_terminals_and_undo_on_backspace()
     {
        let mut engine = ChimeEngine::default();
        let sid = engine.create_session("md.obsidian");
        let toggled = engine.toggle_inline_english(sid);
        assert!(toggled.inline_english_mode);

        // 1. Capitalized `Teh ` -> `The ` (`replace_prev_chars == 3`, `toast_override == "Teh →
        //    The"`)
        for b in *b"Teh" {
            let r = engine.process_key(sid, key(b, 0), 500);
            assert!(!r.handled);
        }
        let r_space = engine.process_key(sid, key(b' ', 0x31), 500);
        assert!(r_space.handled);
        assert_eq!(r_space.replace_prev_chars, 3);
        assert_eq!(r_space.committed_text, "The ");
        assert_eq!(r_space.toast_override, "Teh → The");

        // 2. Press single `Backspace` (`0x33`) -> instant undo back to `"Teh"` AND suppresses
        //    future auto-correct on `"teh"`!
        let r_undo = engine.process_key(sid, key(0, 0x33), 500);
        assert!(r_undo.handled);
        assert_eq!(r_undo.replace_prev_chars, 4);
        assert_eq!(r_undo.committed_text, "Teh");
        assert!(r_undo.toast_override.contains("Teh"));

        // Pressing Space right after undo keeps `"Teh "` without re-correcting!
        let r_retype_space = engine.process_key(sid, key(b' ', 0x31), 500);
        assert!(!r_retype_space.handled);

        // 3. Sentence punctuation boundary (`recieve.` -> `receive.`) & camelCase exemption
        //    (`useEfect ` -> untouched)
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

        // 2. By default (`suppress_emoji_in_ide = false`), emojis work inside terminals too; when
        //    the user enables `suppress_emoji_in_ide`, auto-emojis are suppressed in IDEs while
        //    explicit `yanwenzi` still works.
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

        let learned_jz =
            engine.record_voice_correction(sid, "机作字体。", "基座字体。", 1_700_000_020);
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
            "unverified ASR OOV hallucination must not pollute Pass 1 or personal memory: {non_history_lines}"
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
        assert!(is_phonetic_repair_of_voice("网上没有一个ISDN的数据库吗？", "ISBN"));
        assert!(is_phonetic_repair_of_voice("我现在自己的C NAPS怎么样？", "Synapse"));
        assert!(is_phonetic_repair_of_voice("然后在TestFly里面设置。", "TestFlight"));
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
            "unverified ASR acronyms/CamelCase must not self-poison user_habits: {after_raw_non_history}"
        );
        // L2 Scene Memory isolation: Chrome `文体` preference must not overtake Ghostty's 20x `问题`.
        for _ in 0..20 {
            engine.user_store.record_commit(
                "wenti",
                "问题",
                "com.mitchellh.ghostty",
                1_710_000_018,
            );
        }
        engine
            .user_store
            .record_negative_feedback("wenti", "问题", "文体");
        let ghostty_wenti = engine
            .user_store
            .score_boost("wenti", "问题", "com.mitchellh.ghostty", 1_710_000_019);
        let ghostty_wenti_alt = engine
            .user_store
            .score_boost("wenti", "文体", "com.mitchellh.ghostty", 1_710_000_019);
        assert!(
            ghostty_wenti > ghostty_wenti_alt,
            "Ghostty L2 scene affinity for 问题 ({ghostty_wenti}) must beat cross-app override 文体 ({ghostty_wenti_alt})"
        );
        engine.inline_english_mode = true;
        for &b in b"Synapse " {
            let _ = engine.process_key(sid, key(b, 0), 1_710_000_020);
        }
        let after_en_type = engine.voice_bias_prompt(sid, 1_710_000_025);
        assert!(
            after_en_type.contains("Synapse"),
            "typed inline English entity `Synapse` must enter voice memory immediately: {after_en_type}"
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
        let resp =
            engine.process_key_with_touch_hint(sid, key(b'o', 0), TouchKeyHint::default(), 100);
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
        assert!(compacted, "exceeding 1200 chars must trigger block compaction");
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
}
