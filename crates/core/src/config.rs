//! Flat, strongly-typed TOML configuration for Chime IME.

use std::path::Path;

use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised when reading, writing, or parsing `config.toml`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// Filesystem I/O error.
    #[error("config I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid TOML syntax or field value.
    #[error("failed to parse Chime TOML config: {0}")]
    TomlDe(#[from] toml::de::Error),
    /// Failed to serialize TOML config.
    #[error("failed to serialize Chime TOML config: {0}")]
    TomlSer(#[from] toml::ser::Error),
}

/// Visual orientation of the floating candidate bar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CandidateLayout {
    /// Single-row horizontal candidate bar.
    #[default]
    Horizontal,
    /// Vertical stacked candidate list.
    Vertical,
}

/// Subtle, low-saturation visual color theme for the floating candidate panel and mode HUD.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateTheme {
    /// Native macOS translucent vibrancy + soft tinted accent (default).
    #[default]
    System,
    /// Apple Pinyin-style frosted popover with solid accent-blue selected pill & white text
    /// (`#27`).
    AppleNative,
    /// Soft misty sky-blue (`雾蓝晴空`).
    MistBlue,
    /// Pale Song celadon / bamboo sage (`淡青玉竹`).
    Celadon,
    /// Warm rice-paper ivory (`宣纸暖白`).
    RicePaper,
    /// Delicate blush pearl (`浅樱烟霞`).
    SakuraMist,
    /// Calm monochrome ink & stone (`墨玉素灰`).
    InkSlate,
}

/// Modifier shortcut used to toggle inline Chinese/English mode inside Chime (aligned with Sogou &
/// Doubao).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnglishToggleKey {
    /// Either Left Shift (`0x38`) or Right Shift (`0x3C`) clean tap toggles mode (Sogou/Doubao
    /// default).
    #[default]
    BothShift,
    /// Only Left Shift (`0x38`) clean tap toggles mode.
    LeftShift,
    /// Only Right Shift (`0x3C`) clean tap toggles mode.
    RightShift,
    /// `Caps Lock` (`0x39`) toggles inline Chinese/English mode.
    CapsLock,
    /// Disable internal mode-switch key (rely on macOS input source switcher only).
    None,
}

/// Action performed when pressing `Shift` while actively composing Pinyin preedit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShiftCommitMode {
    /// Commit raw ASCII letters and switch into inline English mode (Sogou/Doubao default).
    #[default]
    CommitAndToggle,
    /// Commit raw ASCII letters and remain in Chinese mode (Rime/Sogou power-user mode).
    CommitKeepChinese,
}

/// Offline MLX hold-to-talk voice dictation settings (`[voice]` in `config.toml`).
///
/// Disabled by default (`enabled = false`) with zero bundled model weights; enabling guides the
/// user to download the verified on-demand `Qwen3-ASR-0.6B` MLX pack, and disabling prompts to
/// reclaim 100% of downloaded voice storage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[allow(clippy::struct_excessive_bools)]
pub struct VoiceConfig {
    /// Master switch for hold-to-talk offline voice dictation (default `false`).
    pub enabled: bool,
    /// Modifier held to dictate (`right_option`, `left_option`, `any_option`, `right_command`,
    /// `right_control`, `fn`).
    pub hotkey: String,
    /// Stream incremental live previews while speaking (default `true`, toggleable).
    pub live_preview: bool,
    /// Inject read-only personal entities and recent rolling context as ASR system prompt biasing.
    pub context_biasing: bool,
    /// Maximum single-utterance recording duration in seconds (`10..=1800`, default `600`).
    pub max_record_secs: u64,
    /// Post-processing output style (`"raw"`, `"light_clean"` default, `"written_polish"`).
    pub output_style: String,
    /// Optional user-defined spoken filler words/phrases (comma/newline separated) evaluated under
    /// `written_polish` via resident `BI-12L` semantic scoring.
    pub custom_fillers: String,
    /// Local flight-recorder debug mode: persists per-utterance 16 kHz WAV audio + full Pass 1 /
    /// RAG / Pass 2 traces in local SQLite (`user_store.db`) for offline scoring and fine-tuning.
    pub debug_mode: bool,
    /// Allow triggering voice dictation even when no editable text field is focused, copying the
    /// final transcript to the system clipboard instead (opt-in, default `false`, GitHub #23).
    pub allow_clipboard_fallback: bool,
    /// Automatically exit idle `--voice-worker` and `--rewrite-worker` subprocesses after
    /// `idle_unload_minutes` to reclaim Metal unified memory (default `false` = stay resident for
    /// zero cold-start latency, `clade:DES-409`).
    pub auto_unload_idle: bool,
    /// Idle timeout in minutes before auto-unloading voice & rewrite workers when
    /// `auto_unload_idle` is enabled (`1..=1440`, default `5`).
    pub idle_unload_minutes: u64,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            hotkey: "right_option".to_string(),
            live_preview: true,
            context_biasing: true,
            max_record_secs: 600,
            output_style: "light_clean".to_string(),
            custom_fillers: String::new(),
            debug_mode: false,
            allow_clipboard_fallback: false,
            auto_unload_idle: false,
            idle_unload_minutes: 5,
        }
    }
}

impl VoiceConfig {
    /// Returns the effective worker idle exit timeout in seconds (`0` = stay resident forever).
    #[must_use]
    pub fn effective_idle_timeout_secs(&self) -> u64 {
        if self.auto_unload_idle {
            self.idle_unload_minutes.clamp(1, 1440) * 60
        } else {
            0
        }
    }
}

/// Root user configuration stored at `~/Library/Application Support/Chime/config.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct ChimeConfig {
    /// Active keyboard scheme (`full`, `xiaohe`, `ziranma`, `microsoft`).
    #[serde(default)]
    pub scheme: ShuangpinScheme,
    /// Fuzzy Pinyin rules.
    #[serde(default)]
    pub fuzzy: FuzzyConfig,
    /// Automatically insert half-width spaces at Chinese-English and Chinese-number boundaries.
    #[serde(default = "default_true")]
    pub pangu_spacing: bool,
    /// Convert ASCII punctuation into full-width Chinese punctuation (with smart `3.14` / `12:30`
    /// numeric exemption).
    #[serde(default = "default_true")]
    pub chinese_punctuation: bool,
    /// Internal Chinese/English toggle shortcut (`both_shift` default).
    #[serde(default)]
    pub english_toggle_key: EnglishToggleKey,
    /// Preedit behavior when tapping `Shift` during active Pinyin input.
    #[serde(default)]
    pub shift_commit_mode: ShiftCommitMode,
    /// Treat words starting with an uppercase letter (`Hello`, `Mac`) as direct English input.
    #[serde(default = "default_true")]
    pub uppercase_triggers_english: bool,
    /// Automatically correct clear English spelling & motor-slip typos in both Chinese/mixed mode
    /// and inline `En` mode (with 1-key `Backspace` undo).
    #[serde(default = "default_true")]
    pub english_auto_correct: bool,
    /// Show a brief floating `[中]` / `[英]` HUD badge near the cursor when switching mode.
    #[serde(default = "default_true")]
    pub show_status_toast: bool,
    /// Enable `-` / `=` candidate page turning.
    #[serde(default = "default_true")]
    pub minus_equal_paging: bool,
    /// Enable `[` / `]` candidate page turning.
    #[serde(default)]
    pub bracket_paging: bool,
    /// Enable `,` / `.` candidate page turning when multiple pages exist.
    #[serde(default)]
    pub comma_period_paging: bool,
    /// Enable `;` / `'` quick selection of 2nd and 3rd candidates.
    #[serde(default)]
    pub semicolon_apostrophe_select: bool,
    /// Opt-in local recording of typing pairs in `user_store.db` for personal Colab `LoRA` export.
    #[serde(default)]
    pub record_training_samples: bool,
    /// Anti-jitter freeze window in milliseconds for asynchronous Stage-2 neural reranking.
    #[serde(default = "default_anti_jitter_ms")]
    pub anti_jitter_ms: u64,
    /// Number of candidates displayed per page (`3..=9`).
    #[serde(default = "default_page_size")]
    pub page_size: usize,
    /// Candidate font size in points (`13..=28`, default `15`, GitHub #28).
    #[serde(default = "default_candidate_font_size")]
    pub candidate_font_size: u32,
    /// Candidate window layout orientation.
    #[serde(default)]
    pub candidate_layout: CandidateLayout,
    /// Subtle candidate panel color palette (`system`, `apple_native`, `mist_blue`, `celadon`,
    /// `rice_paper`, `sakura_mist`, `ink_slate`).
    #[serde(default)]
    pub candidate_theme: CandidateTheme,
    /// Automatically check static `releases-manifest.json` once every 24h for app/pack updates
    /// (read-only HTTPS GET, zero telemetry or device identifiers).
    #[serde(default = "default_true")]
    pub auto_check_updates: bool,
    /// Optional HTTP/HTTPS/SOCKS5 proxy URL for update checks and model/pack downloads (e.g.
    /// `http://127.0.0.1:7890` or `socks5://127.0.0.1:7890`; empty inherits macOS system proxy,
    /// GitHub #42).
    #[serde(default)]
    pub network_proxy: String,
    /// Expand offline date/time shortcuts (`rq`/`riqi`/`date`, `sj`/`shijian`/`time`,
    /// `xq`/`xingqi`/`week`) into candidate slots `#2..#4` (default `true`, GitHub #41).
    #[serde(default = "default_true")]
    pub date_time_shortcuts: bool,
    /// Surface offline Unicode Emoji suggestions in the candidate bar.
    #[serde(default = "default_true")]
    pub emoji_suggestions: bool,
    /// Surface offline Kaomoji (颜文字) suggestions in the candidate bar.
    #[serde(default = "default_true")]
    pub kaomoji_suggestions: bool,
    /// Suppress automatic word-triggered Emoji/Kaomoji suggestions inside terminals & IDEs
    /// (explicit browse keywords such as `emoji` / `yanwenzi` still work).
    #[serde(default)]
    pub suppress_emoji_in_ide: bool,
    /// Enable optional confidence-gated Two-Tier local MLX reranking (`Qwen3-1.7B/4B-Base` 4-bit).
    #[serde(default)]
    pub tier2_enabled: bool,
    /// Optional local directory containing an MLX 4-bit Qwen3-Base bundle (`config.json`,
    /// `vocab.json`, `merges.txt`, `model.safetensors`). Empty defaults to
    /// `~/Library/Application Support/Chime/models/tier2`.
    #[serde(default)]
    pub tier2_model_dir: String,
    /// Escalate to Tier-2 only when Tier-1 `score[0] - score[1] < tier2_margin_threshold`.
    #[serde(default = "default_tier2_margin")]
    pub tier2_margin_threshold: f32,
    /// Interpolation weight for Tier-2 LM log-probability (`0.45` => `0.55 * T1 + 0.45 * T2`).
    #[serde(default = "default_tier2_alpha")]
    pub tier2_alpha: f32,
    /// Enable asynchronous `EAGLE-1L` neural multi-character ghost-Tab continuation (`⇥ Tab`).
    #[serde(default = "default_true")]
    pub neural_ghost_tab: bool,
    /// Enable asynchronous `SmartPunctHead` post-commit punctuation hints (`？/！/。/，`).
    #[serde(default = "default_true")]
    pub smart_punct_ghost: bool,
    /// 100% offline MLX hold-to-talk voice dictation settings (disabled by default).
    #[serde(default)]
    pub voice: VoiceConfig,
}

const fn default_true() -> bool {
    true
}

const fn default_anti_jitter_ms() -> u64 {
    60
}

const fn default_page_size() -> usize {
    5
}

const fn default_candidate_font_size() -> u32 {
    15
}

const fn default_tier2_margin() -> f32 {
    2.2
}

const fn default_tier2_alpha() -> f32 {
    0.45
}

impl Default for ChimeConfig {
    fn default() -> Self {
        Self {
            scheme: ShuangpinScheme::Full,
            fuzzy: FuzzyConfig::default(),
            pangu_spacing: true,
            chinese_punctuation: true,
            english_toggle_key: EnglishToggleKey::BothShift,
            shift_commit_mode: ShiftCommitMode::CommitAndToggle,
            uppercase_triggers_english: true,
            english_auto_correct: true,
            show_status_toast: true,
            minus_equal_paging: true,
            bracket_paging: false,
            comma_period_paging: false,
            semicolon_apostrophe_select: false,
            record_training_samples: false,
            anti_jitter_ms: 60,
            page_size: 5,
            candidate_font_size: 15,
            candidate_layout: CandidateLayout::Horizontal,
            candidate_theme: CandidateTheme::System,
            auto_check_updates: true,
            network_proxy: String::new(),
            date_time_shortcuts: true,
            emoji_suggestions: true,
            kaomoji_suggestions: true,
            suppress_emoji_in_ide: false,
            tier2_enabled: false,
            tier2_model_dir: String::new(),
            tier2_margin_threshold: 2.2,
            tier2_alpha: 0.45,
            neural_ghost_tab: true,
            smart_punct_ghost: true,
            voice: VoiceConfig::default(),
        }
    }
}

impl ChimeConfig {
    /// Parses configuration from a TOML string.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::TomlDe`] if the string is not valid TOML.
    pub fn from_toml_str(raw: &str) -> Result<Self, ConfigError> {
        let mut cfg: Self = toml::from_str(raw)?;
        cfg.page_size = cfg.page_size.clamp(3, 9);
        cfg.candidate_font_size = cfg.candidate_font_size.clamp(13, 28);
        cfg.network_proxy = cfg.network_proxy.trim().to_string();
        cfg.tier2_margin_threshold = cfg.tier2_margin_threshold.clamp(0.5, 10.0);
        cfg.tier2_alpha = cfg.tier2_alpha.clamp(0.0, 1.0);
        cfg.voice.max_record_secs = cfg.voice.max_record_secs.clamp(10, 1800);
        cfg.voice.idle_unload_minutes = cfg.voice.idle_unload_minutes.clamp(1, 1440);
        cfg.voice.output_style = normalize_voice_output_style(&cfg.voice.output_style);
        cfg.voice.custom_fillers = cfg.voice.custom_fillers.trim().to_string();
        Ok(cfg)
    }

    /// Loads `config.toml` from `path`, or writes and returns [`Self::default()`] if absent.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if reading or parsing an existing file fails.
    pub fn load_or_init(path: &Path) -> Result<Self, ConfigError> {
        if path.exists() {
            let raw = std::fs::read_to_string(path)?;
            Self::from_toml_str(&raw)
        } else {
            let cfg = Self::default();
            cfg.save(path)?;
            Ok(cfg)
        }
    }

    /// Saves this configuration atomically as human-readable TOML to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if serialization or file write fails.
    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut clean = self.clone();
        clean.page_size = clean.page_size.clamp(3, 9);
        clean.candidate_font_size = clean.candidate_font_size.clamp(13, 28);
        clean.network_proxy = clean.network_proxy.trim().to_string();
        clean.tier2_margin_threshold = clean.tier2_margin_threshold.clamp(0.5, 10.0);
        clean.tier2_alpha = clean.tier2_alpha.clamp(0.0, 1.0);
        clean.voice.max_record_secs = clean.voice.max_record_secs.clamp(10, 1800);
        clean.voice.idle_unload_minutes = clean.voice.idle_unload_minutes.clamp(1, 1440);
        clean.voice.output_style = normalize_voice_output_style(&clean.voice.output_style);
        clean.voice.custom_fillers = clean.voice.custom_fillers.trim().to_string();
        let encoded = toml::to_string_pretty(&clean)?;
        std::fs::write(path, encoded)?;
        Ok(())
    }
}

fn normalize_voice_output_style(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "raw" => "raw".to_string(),
        "written_polish" | "written" | "polish" => "written_polish".to_string(),
        _ => "light_clean".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tier2_config_defaults_and_clamping() -> Result<(), ConfigError> {
        let defaults = ChimeConfig::from_toml_str("")?;
        assert!(!defaults.tier2_enabled);
        assert_eq!(defaults.tier2_model_dir, "");
        assert!((defaults.tier2_margin_threshold - 2.2).abs() < 1e-6);
        assert!((defaults.tier2_alpha - 0.45).abs() < 1e-6);
        assert!(defaults.neural_ghost_tab);
        assert!(defaults.smart_punct_ghost);

        let clamped = ChimeConfig::from_toml_str(
            r#"
tier2_enabled = true
tier2_model_dir = "~/models/qwen3-4b"
tier2_margin_threshold = 99.0
tier2_alpha = -0.5
"#,
        )?;
        assert!(clamped.tier2_enabled);
        assert_eq!(clamped.tier2_model_dir, "~/models/qwen3-4b");
        assert!((clamped.tier2_margin_threshold - 10.0).abs() < 1e-6);
        assert!((clamped.tier2_alpha - 0.0).abs() < 1e-6);
        assert!(!defaults.voice.enabled);
        assert!(defaults.voice.live_preview);
        assert!(defaults.voice.context_biasing);
        assert_eq!(defaults.voice.hotkey, "right_option");
        assert_eq!(defaults.voice.max_record_secs, 600);
        assert_eq!(defaults.voice.output_style, "light_clean");
        assert_eq!(defaults.voice.custom_fillers, "");
        assert!(!defaults.voice.auto_unload_idle);
        assert_eq!(defaults.voice.idle_unload_minutes, 5);
        assert_eq!(defaults.voice.effective_idle_timeout_secs(), 0);

        let voice_clamped = ChimeConfig::from_toml_str(
            r#"
[voice]
enabled = true
hotkey = "fn"
live_preview = false
max_record_secs = 9999
output_style = "WRITTEN_POLISH"
custom_fillers = "  那个, 就是说  "
auto_unload_idle = true
idle_unload_minutes = 9999
"#,
        )?;
        assert!(voice_clamped.voice.enabled);
        assert_eq!(voice_clamped.voice.hotkey, "fn");
        assert!(!voice_clamped.voice.live_preview);
        assert_eq!(voice_clamped.voice.max_record_secs, 1800);
        assert_eq!(voice_clamped.voice.output_style, "written_polish");
        assert_eq!(voice_clamped.voice.custom_fillers, "那个, 就是说");
        assert!(voice_clamped.voice.auto_unload_idle);
        assert_eq!(voice_clamped.voice.idle_unload_minutes, 1440);
        assert_eq!(voice_clamped.voice.effective_idle_timeout_secs(), 1440 * 60);

        let voice_min_idle = ChimeConfig::from_toml_str(
            r#"
[voice]
auto_unload_idle = true
idle_unload_minutes = 0
"#,
        )?;
        assert_eq!(voice_min_idle.voice.idle_unload_minutes, 1);
        assert_eq!(voice_min_idle.voice.effective_idle_timeout_secs(), 60);

        let voice_fallback = ChimeConfig::from_toml_str(
            r#"
[voice]
output_style = "unknown_mode"
"#,
        )?;
        assert_eq!(voice_fallback.voice.output_style, "light_clean");
        Ok(())
    }
}
