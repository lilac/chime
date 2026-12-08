import AppKit
import ApplicationServices
import Carbon
import CChimeFFI
import Foundation
import InputMethodKit
import os

/// C-ABI wake trampoline called from the background Metal GPU worker thread as soon as an
/// asynchronous Route-A, rerank, or ghost result is pushed (`clade:RFC-64` M4.2).
private func chimeAsyncWakeTrampoline(_: UnsafeMutableRawPointer?) {
    DispatchQueue.main.async {
        MainActor.assumeIsolated {
            ChimeEngineBridge.shared.handleAsyncWakeFromWorker()
        }
    }
}

/// Decoded candidate item returned across the narrow C-ABI boundary.
public struct ChimeCandidate: Decodable, Sendable, Equatable {
    public let text: String
    public let score: Float
    public let kind: String
    public let consumed_bytes: Int
}

/// Synchronous keystroke response snapshot (< 2ms hot path).
public struct ChimeResponse: Decodable, Sendable, Equatable {
    public let handled: Bool
    public let committed_text: String
    public let preedit_text: String
    public let candidates: [ChimeCandidate]
    public let highlighted_index: Int
    public let page_index: Int
    public let total_pages: Int
    public let inline_english_mode: Bool
    public let chinese_punctuation: Bool
    public let grid_expanded: Bool
    public let ghost_text: String
    public let candidate_layout: String
    public let candidate_font_size: Int
    public let show_status_toast: Bool
    public let replace_prev_chars: Int
    public let toast_override: String
    public let generation_id: UInt64

    enum CodingKeys: String, CodingKey {
        case handled
        case committed_text
        case preedit_text
        case candidates
        case highlighted_index
        case page_index
        case total_pages
        case inline_english_mode
        case chinese_punctuation
        case grid_expanded
        case ghost_text
        case candidate_layout
        case candidate_font_size
        case show_status_toast
        case replace_prev_chars
        case toast_override
        case generation_id
    }

    public init(
        handled: Bool,
        committed_text: String,
        preedit_text: String,
        candidates: [ChimeCandidate],
        highlighted_index: Int,
        page_index: Int,
        total_pages: Int,
        inline_english_mode: Bool,
        chinese_punctuation: Bool,
        grid_expanded: Bool,
        ghost_text: String,
        candidate_layout: String,
        candidate_font_size: Int = 15,
        show_status_toast: Bool = true,
        replace_prev_chars: Int = 0,
        toast_override: String = "",
        generation_id: UInt64
    ) {
        self.handled = handled
        self.committed_text = committed_text
        self.preedit_text = preedit_text
        self.candidates = candidates
        self.highlighted_index = highlighted_index
        self.page_index = page_index
        self.total_pages = total_pages
        self.inline_english_mode = inline_english_mode
        self.chinese_punctuation = chinese_punctuation
        self.grid_expanded = grid_expanded
        self.ghost_text = ghost_text
        self.candidate_layout = candidate_layout
        self.candidate_font_size = candidate_font_size
        self.show_status_toast = show_status_toast
        self.replace_prev_chars = replace_prev_chars
        self.toast_override = toast_override
        self.generation_id = generation_id
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.handled = try c.decode(Bool.self, forKey: .handled)
        self.committed_text = try c.decode(String.self, forKey: .committed_text)
        self.preedit_text = try c.decode(String.self, forKey: .preedit_text)
        self.candidates = try c.decode([ChimeCandidate].self, forKey: .candidates)
        self.highlighted_index = try c.decode(Int.self, forKey: .highlighted_index)
        self.page_index = try c.decode(Int.self, forKey: .page_index)
        self.total_pages = try c.decode(Int.self, forKey: .total_pages)
        self.inline_english_mode = try c.decode(Bool.self, forKey: .inline_english_mode)
        self.chinese_punctuation = try c.decode(Bool.self, forKey: .chinese_punctuation)
        self.grid_expanded = try c.decode(Bool.self, forKey: .grid_expanded)
        self.ghost_text = try c.decode(String.self, forKey: .ghost_text)
        self.candidate_layout = try c.decode(String.self, forKey: .candidate_layout)
        self.candidate_font_size = (try? c.decode(Int.self, forKey: .candidate_font_size)) ?? 15
        self.show_status_toast = (try? c.decode(Bool.self, forKey: .show_status_toast)) ?? true
        self.replace_prev_chars = (try? c.decode(Int.self, forKey: .replace_prev_chars)) ?? 0
        self.toast_override = (try? c.decode(String.self, forKey: .toast_override)) ?? ""
        self.generation_id = try c.decode(UInt64.self, forKey: .generation_id)
    }

    public static let unhandled = ChimeResponse(
        handled: false,
        committed_text: "",
        preedit_text: "",
        candidates: [],
        highlighted_index: 0,
        page_index: 0,
        total_pages: 0,
        inline_english_mode: false,
        chinese_punctuation: true,
        grid_expanded: false,
        ghost_text: "",
        candidate_layout: "horizontal",
        candidate_font_size: 15,
        show_status_toast: true,
        generation_id: 0
    )
}

/// Fuzzy Pinyin configuration mirrored for SwiftUI Settings binding.
public struct ChimeFuzzyDTO: Codable, Sendable, Equatable {
    public var z_zh: Bool
    public var c_ch: Bool
    public var s_sh: Bool
    public var n_l: Bool
    public var f_h: Bool
    public var r_l: Bool
    public var an_ang: Bool
    public var en_eng: Bool
    public var in_ing: Bool
    public var ian_iang: Bool
    public var uan_uang: Bool
    public var ue_ve: Bool
    public var fuzzy_penalty: Float

    public static let `default` = ChimeFuzzyDTO(
        z_zh: false, c_ch: false, s_sh: false, n_l: false, f_h: false, r_l: false,
        an_ang: false, en_eng: false, in_ing: false, ian_iang: false, uan_uang: false,
        ue_ve: true,
        fuzzy_penalty: 0.52
    )

    public init(
        z_zh: Bool, c_ch: Bool, s_sh: Bool, n_l: Bool, f_h: Bool, r_l: Bool,
        an_ang: Bool, en_eng: Bool, in_ing: Bool, ian_iang: Bool, uan_uang: Bool,
        ue_ve: Bool = true,
        fuzzy_penalty: Float = 0.52
    ) {
        self.z_zh = z_zh
        self.c_ch = c_ch
        self.s_sh = s_sh
        self.n_l = n_l
        self.f_h = f_h
        self.r_l = r_l
        self.an_ang = an_ang
        self.en_eng = en_eng
        self.in_ing = in_ing
        self.ian_iang = ian_iang
        self.uan_uang = uan_uang
        self.ue_ve = ue_ve
        self.fuzzy_penalty = fuzzy_penalty
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.z_zh = try c.decodeIfPresent(Bool.self, forKey: .z_zh) ?? false
        self.c_ch = try c.decodeIfPresent(Bool.self, forKey: .c_ch) ?? false
        self.s_sh = try c.decodeIfPresent(Bool.self, forKey: .s_sh) ?? false
        self.n_l = try c.decodeIfPresent(Bool.self, forKey: .n_l) ?? false
        self.f_h = try c.decodeIfPresent(Bool.self, forKey: .f_h) ?? false
        self.r_l = try c.decodeIfPresent(Bool.self, forKey: .r_l) ?? false
        self.an_ang = try c.decodeIfPresent(Bool.self, forKey: .an_ang) ?? false
        self.en_eng = try c.decodeIfPresent(Bool.self, forKey: .en_eng) ?? false
        self.in_ing = try c.decodeIfPresent(Bool.self, forKey: .in_ing) ?? false
        self.ian_iang = try c.decodeIfPresent(Bool.self, forKey: .ian_iang) ?? false
        self.uan_uang = try c.decodeIfPresent(Bool.self, forKey: .uan_uang) ?? false
        self.ue_ve = try c.decodeIfPresent(Bool.self, forKey: .ue_ve) ?? true
        self.fuzzy_penalty = try c.decodeIfPresent(Float.self, forKey: .fuzzy_penalty) ?? 0.52
    }
}

/// Offline MLX hold-to-talk voice dictation settings (`[voice]` in `config.toml`).
public struct ChimeVoiceConfigDTO: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var hotkey: String
    public var live_preview: Bool
    public var context_biasing: Bool
    public var max_record_secs: UInt64
    public var output_style: String
    public var custom_fillers: String
    public var debug_mode: Bool
    public var allow_clipboard_fallback: Bool
    public var auto_unload_idle: Bool
    public var idle_unload_minutes: UInt64

    /// Effective worker idle exit timeout in seconds (`0` = stay resident forever).
    public var effectiveIdleTimeoutSecs: UInt64 {
        guard auto_unload_idle else { return 0 }
        return min(1440, max(1, idle_unload_minutes)) * 60
    }

    public static let `default` = ChimeVoiceConfigDTO(
        enabled: false,
        hotkey: "right_option",
        live_preview: true,
        context_biasing: true,
        max_record_secs: 600,
        output_style: "light_clean",
        custom_fillers: "",
        debug_mode: false,
        allow_clipboard_fallback: false,
        auto_unload_idle: false,
        idle_unload_minutes: 5
    )

    public init(
        enabled: Bool = false,
        hotkey: String = "right_option",
        live_preview: Bool = true,
        context_biasing: Bool = true,
        max_record_secs: UInt64 = 600,
        output_style: String = "light_clean",
        custom_fillers: String = "",
        debug_mode: Bool = false,
        allow_clipboard_fallback: Bool = false,
        auto_unload_idle: Bool = false,
        idle_unload_minutes: UInt64 = 5
    ) {
        self.enabled = enabled
        self.hotkey = hotkey
        self.live_preview = live_preview
        self.context_biasing = context_biasing
        self.max_record_secs = max_record_secs
        self.output_style = output_style
        self.custom_fillers = custom_fillers
        self.debug_mode = debug_mode
        self.allow_clipboard_fallback = allow_clipboard_fallback
        self.auto_unload_idle = auto_unload_idle
        self.idle_unload_minutes = idle_unload_minutes
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = Self.default
        self.enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? d.enabled
        self.hotkey = try c.decodeIfPresent(String.self, forKey: .hotkey) ?? d.hotkey
        self.live_preview = try c.decodeIfPresent(Bool.self, forKey: .live_preview) ?? d.live_preview
        self.context_biasing = try c.decodeIfPresent(Bool.self, forKey: .context_biasing) ?? d.context_biasing
        self.max_record_secs = try c.decodeIfPresent(UInt64.self, forKey: .max_record_secs) ?? d.max_record_secs
        self.output_style = try c.decodeIfPresent(String.self, forKey: .output_style) ?? d.output_style
        self.custom_fillers = try c.decodeIfPresent(String.self, forKey: .custom_fillers) ?? d.custom_fillers
        self.debug_mode = try c.decodeIfPresent(Bool.self, forKey: .debug_mode) ?? d.debug_mode
        self.allow_clipboard_fallback = try c.decodeIfPresent(Bool.self, forKey: .allow_clipboard_fallback) ?? d.allow_clipboard_fallback
        self.auto_unload_idle = try c.decodeIfPresent(Bool.self, forKey: .auto_unload_idle) ?? d.auto_unload_idle
        self.idle_unload_minutes = try c.decodeIfPresent(UInt64.self, forKey: .idle_unload_minutes) ?? d.idle_unload_minutes
    }
}

/// Full engine configuration mirrored for SwiftUI Settings binding.
public struct ChimeConfigDTO: Codable, Sendable, Equatable {
    public var scheme: String
    public var fuzzy: ChimeFuzzyDTO
    public var pangu_spacing: Bool
    public var chinese_punctuation: Bool
    public var english_toggle_key: String
    public var shift_commit_mode: String
    public var uppercase_triggers_english: Bool
    public var english_auto_correct: Bool
    public var show_status_toast: Bool
    public var minus_equal_paging: Bool
    public var bracket_paging: Bool
    public var comma_period_paging: Bool
    public var semicolon_apostrophe_select: Bool
    public var record_training_samples: Bool
    public var anti_jitter_ms: UInt64
    public var page_size: Int
    public var candidate_font_size: Int
    public var candidate_layout: String
    public var candidate_theme: String
    public var auto_check_updates: Bool
    public var network_proxy: String
    public var date_time_shortcuts: Bool
    public var emoji_suggestions: Bool
    public var kaomoji_suggestions: Bool
    public var suppress_emoji_in_ide: Bool
    public var tier2_enabled: Bool
    public var tier2_model_dir: String
    public var tier2_margin_threshold: Double
    public var tier2_alpha: Double
    public var neural_ghost_tab: Bool
    public var smart_punct_ghost: Bool
    public var voice: ChimeVoiceConfigDTO

    public static let `default` = ChimeConfigDTO(
        scheme: "full",
        fuzzy: .default,
        pangu_spacing: true,
        chinese_punctuation: true,
        english_toggle_key: "both_shift",
        shift_commit_mode: "commit_and_toggle",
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
        candidate_layout: "horizontal",
        candidate_theme: "system",
        auto_check_updates: true,
        network_proxy: "",
        date_time_shortcuts: true,
        emoji_suggestions: true,
        kaomoji_suggestions: true,
        suppress_emoji_in_ide: false,
        tier2_enabled: false,
        tier2_model_dir: "",
        tier2_margin_threshold: 2.2,
        tier2_alpha: 0.45,
        neural_ghost_tab: true,
        smart_punct_ghost: true,
        voice: .default
    )

    public init(
        scheme: String,
        fuzzy: ChimeFuzzyDTO,
        pangu_spacing: Bool,
        chinese_punctuation: Bool,
        english_toggle_key: String,
        shift_commit_mode: String,
        uppercase_triggers_english: Bool,
        english_auto_correct: Bool,
        show_status_toast: Bool,
        minus_equal_paging: Bool,
        bracket_paging: Bool,
        comma_period_paging: Bool,
        semicolon_apostrophe_select: Bool,
        record_training_samples: Bool,
        anti_jitter_ms: UInt64,
        page_size: Int,
        candidate_font_size: Int,
        candidate_layout: String,
        candidate_theme: String = "system",
        auto_check_updates: Bool,
        network_proxy: String = "",
        date_time_shortcuts: Bool = true,
        emoji_suggestions: Bool,
        kaomoji_suggestions: Bool,
        suppress_emoji_in_ide: Bool,
        tier2_enabled: Bool = false,
        tier2_model_dir: String = "",
        tier2_margin_threshold: Double = 2.2,
        tier2_alpha: Double = 0.45,
        neural_ghost_tab: Bool = true,
        smart_punct_ghost: Bool = true,
        voice: ChimeVoiceConfigDTO = .default
    ) {
        self.scheme = scheme
        self.fuzzy = fuzzy
        self.pangu_spacing = pangu_spacing
        self.chinese_punctuation = chinese_punctuation
        self.english_toggle_key = english_toggle_key
        self.shift_commit_mode = shift_commit_mode
        self.uppercase_triggers_english = uppercase_triggers_english
        self.english_auto_correct = english_auto_correct
        self.show_status_toast = show_status_toast
        self.minus_equal_paging = minus_equal_paging
        self.bracket_paging = bracket_paging
        self.comma_period_paging = comma_period_paging
        self.semicolon_apostrophe_select = semicolon_apostrophe_select
        self.record_training_samples = record_training_samples
        self.anti_jitter_ms = anti_jitter_ms
        self.page_size = page_size
        self.candidate_font_size = candidate_font_size
        self.candidate_layout = candidate_layout
        self.candidate_theme = candidate_theme
        self.auto_check_updates = auto_check_updates
        self.network_proxy = network_proxy
        self.date_time_shortcuts = date_time_shortcuts
        self.emoji_suggestions = emoji_suggestions
        self.kaomoji_suggestions = kaomoji_suggestions
        self.suppress_emoji_in_ide = suppress_emoji_in_ide
        self.tier2_enabled = tier2_enabled
        self.tier2_model_dir = tier2_model_dir
        self.tier2_margin_threshold = tier2_margin_threshold
        self.tier2_alpha = tier2_alpha
        self.neural_ghost_tab = neural_ghost_tab
        self.smart_punct_ghost = smart_punct_ghost
        self.voice = voice
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.scheme = try c.decodeIfPresent(String.self, forKey: .scheme) ?? "full"
        self.fuzzy = try c.decodeIfPresent(ChimeFuzzyDTO.self, forKey: .fuzzy) ?? .default
        self.pangu_spacing = try c.decodeIfPresent(Bool.self, forKey: .pangu_spacing) ?? true
        self.chinese_punctuation = try c.decodeIfPresent(Bool.self, forKey: .chinese_punctuation) ?? true
        self.english_toggle_key = try c.decodeIfPresent(String.self, forKey: .english_toggle_key) ?? "both_shift"
        self.shift_commit_mode = try c.decodeIfPresent(String.self, forKey: .shift_commit_mode) ?? "commit_and_toggle"
        self.uppercase_triggers_english = try c.decodeIfPresent(Bool.self, forKey: .uppercase_triggers_english) ?? true
        self.english_auto_correct = try c.decodeIfPresent(Bool.self, forKey: .english_auto_correct) ?? true
        self.show_status_toast = try c.decodeIfPresent(Bool.self, forKey: .show_status_toast) ?? true
        self.minus_equal_paging = try c.decodeIfPresent(Bool.self, forKey: .minus_equal_paging) ?? true
        self.bracket_paging = try c.decodeIfPresent(Bool.self, forKey: .bracket_paging) ?? false
        self.comma_period_paging = try c.decodeIfPresent(Bool.self, forKey: .comma_period_paging) ?? false
        self.semicolon_apostrophe_select = try c.decodeIfPresent(Bool.self, forKey: .semicolon_apostrophe_select) ?? false
        self.record_training_samples = try c.decodeIfPresent(Bool.self, forKey: .record_training_samples) ?? false
        self.anti_jitter_ms = try c.decodeIfPresent(UInt64.self, forKey: .anti_jitter_ms) ?? 60
        self.page_size = try c.decodeIfPresent(Int.self, forKey: .page_size) ?? 5
        self.candidate_font_size = try c.decodeIfPresent(Int.self, forKey: .candidate_font_size) ?? 15
        self.candidate_layout = try c.decodeIfPresent(String.self, forKey: .candidate_layout) ?? "horizontal"
        self.candidate_theme = try c.decodeIfPresent(String.self, forKey: .candidate_theme) ?? "system"
        self.auto_check_updates = try c.decodeIfPresent(Bool.self, forKey: .auto_check_updates) ?? true
        self.network_proxy = try c.decodeIfPresent(String.self, forKey: .network_proxy) ?? ""
        self.date_time_shortcuts = try c.decodeIfPresent(Bool.self, forKey: .date_time_shortcuts) ?? true
        self.emoji_suggestions = try c.decodeIfPresent(Bool.self, forKey: .emoji_suggestions) ?? true
        self.kaomoji_suggestions = try c.decodeIfPresent(Bool.self, forKey: .kaomoji_suggestions) ?? true
        self.suppress_emoji_in_ide = try c.decodeIfPresent(Bool.self, forKey: .suppress_emoji_in_ide) ?? false
        self.tier2_enabled = try c.decodeIfPresent(Bool.self, forKey: .tier2_enabled) ?? false
        self.tier2_model_dir = try c.decodeIfPresent(String.self, forKey: .tier2_model_dir) ?? ""
        self.tier2_margin_threshold = try c.decodeIfPresent(Double.self, forKey: .tier2_margin_threshold) ?? 2.2
        self.tier2_alpha = try c.decodeIfPresent(Double.self, forKey: .tier2_alpha) ?? 0.45
        self.neural_ghost_tab = try c.decodeIfPresent(Bool.self, forKey: .neural_ghost_tab) ?? true
        self.smart_punct_ghost = try c.decodeIfPresent(Bool.self, forKey: .smart_punct_ghost) ?? true
        self.voice = try c.decodeIfPresent(ChimeVoiceConfigDTO.self, forKey: .voice) ?? .default
    }
}

/// Summary of a mounted `.imepack` cartridge reported by `chime_get_status_json`.
public struct ChimeInstalledPackDTO: Decodable, Sendable, Equatable, Identifiable {
    public let id: String
    public let name: String
    public let version: String
    public let has_lora: Bool
}

/// Live engine diagnostic metrics displayed in SwiftUI Settings.
public struct ChimeStatusDTO: Decodable, Sendable, Equatable {
    public let scheme: String
    public let pinyin_keys: Int
    public let word_entries: Int
    public let learned_habits: Int
    public let neural_loaded: Bool
    public let tier2_loaded: Bool?
    public let tier2_model_dir: String?
    public let installed_packs: Int?
    public let active_loras: Int?
    public let pack_details: [ChimeInstalledPackDTO]?
}

/// MainActor-isolated coordinator owning the persistent Rust `ChimeEngineHandle` and lightweight
/// per-controller metadata keyed by `ObjectIdentifier`.
@MainActor
public final class ChimeEngineBridge {
    public static let shared = ChimeEngineBridge()

    private struct ControllerSlot {
        var sessionId: UInt64
        var lastCaretRect: NSRect
        var hasObservedCaret: Bool
        var hadMarkedPreedit: Bool
        var inInlineEnglishWord: Bool
        weak var lastClientObject: AnyObject?
    }

    private var handle: OpaquePointer?
    private let decoder = JSONDecoder()
    private let encoder = JSONEncoder()
    private let signposter = OSSignposter(subsystem: "app.tyrchen.chime", category: "IME")
    private var memoryPressureSource: DispatchSourceMemoryPressure?
    private var slots: [ObjectIdentifier: ControllerSlot] = [:]
    private var pollTasks: [ObjectIdentifier: Task<Void, Never>] = [:]
    public var activeControllerKey: ObjectIdentifier?

    // Engine-wide modifier tap & English mode state (shared across windows like Sogou / Doubao)
    private var cachedConfig: ChimeConfigDTO = .default
    private var inlineEnglishModeGlobal: Bool = false
    private var shiftDownUptime: TimeInterval?
    private var shiftDownSide: UInt16? // 0x38 = left, 0x3C = right, 0 = generic
    private var keyOrMouseDuringShift: Bool = false
    private var lastProcessedFlagsUptime: TimeInterval = 0
    private var lastProcessedFlagsMask: UInt = 0
    private var lastModeToggleUptime: TimeInterval = 0
    private var enStatusItem: NSStatusItem?

    private init() {
        let appSupport = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Chime", isDirectory: true)
            .path ?? ""
        let bundleRes = Bundle.main.resourcePath ?? ""

        self.handle = appSupport.withCString { supCStr in
            bundleRes.withCString { resCStr in
                chime_engine_new_with_dirs(supCStr, resCStr)
            }
        }
        if let handle = self.handle {
            chime_register_async_wake_callback(handle, nil, chimeAsyncWakeTrampoline)
            let source = DispatchSource.makeMemoryPressureSource(
                eventMask: [.warning, .critical],
                queue: .main
            )
            source.setEventHandler { [weak self] in
                guard let self, let h = self.handle else { return }
                chime_engine_memory_warning(h)
            }
            source.resume()
            self.memoryPressureSource = source
        }
        if let cfg = self.getConfig() {
            self.cachedConfig = cfg
            ChimeNetworkProxy.setProxyURL(cfg.network_proxy)
            CandidatePanel.shared.applyTheme(id: cfg.candidate_theme)
            StatusToastPanel.shared.applyTheme(id: cfg.candidate_theme)
        }

        CandidatePanel.shared.onSelectCandidate = { [weak self] pageRelIdx in
            guard let self, let key = self.activeControllerKey else { return }
            let resp = self.selectCandidateFromPanel(controllerKey: key, index: pageRelIdx)
            self.applyResponseToStoredClient(controllerKey: key, resp: resp)
        }

        CandidatePanel.shared.onToggleGrid = { [weak self] in
            guard let self, let key = self.activeControllerKey else { return }
            let resp = self.toggleGrid(controllerKey: key)
            self.applyResponseToStoredClient(controllerKey: key, resp: resp)
        }

        CandidatePanel.shared.onTogglePunctuation = { [weak self] in
            guard let self, let key = self.activeControllerKey else { return }
            let resp = self.togglePunctuation(controllerKey: key)
            self.applyResponseToStoredClient(controllerKey: key, resp: resp)
            if resp.show_status_toast {
                let caret = self.liveCaretOrMouseRect(for: key)
                StatusToastPanel.shared.show(
                    badge: resp.chinese_punctuation ? "中。" : "英.",
                    caretRect: caret
                )
            }
        }

        CandidatePanel.shared.onToggleEnglish = { [weak self] in
            guard let self else { return }
            let resp = self.toggleEnglish(controllerKey: self.activeControllerKey)
            if let key = self.activeControllerKey {
                self.applyResponseToStoredClient(controllerKey: key, resp: resp)
            }
            self.presentModeChangeFeedback(resp: resp, controllerKey: self.activeControllerKey)
        }

        installGlobalModifierMonitor()
    }

    private func installGlobalModifierMonitor() {
        // `.flagsChanged` and mouse clicks require ZERO Accessibility permission on macOS and catch
        // bare `Shift` taps reliably even in apps/terminals that do not forward idle `flagsChanged`
        // over `IMKInputSession` IPC!
        NSEvent.addGlobalMonitorForEvents(matching: [.flagsChanged, .leftMouseDown, .rightMouseDown]) { [weak self] event in
            let type = event.type
            let input = ChimeKeyInput(event)
            Task { @MainActor [weak self] in
                guard let self else { return }
                if type == .leftMouseDown || type == .rightMouseDown {
                    ChimeVoiceController.shared.noteMouseDown()
                    self.keyOrMouseDuringShift = true
                    if self.inlineEnglishModeGlobal, let key = self.activeControllerKey {
                        self.reset(controllerKey: key)
                    }
                    return
                }
                guard let input else { return }
                guard Self.isChimeSelectedInTIS() else {
                    self.syncMenuBarEnBadge()
                    return
                }
                ChimeVoiceController.shared.handleFlagsChanged(keyCode: input.keyCode, flags: input.flags)
                if let resp = self.pollModifierToggle(
                    controllerKey: self.activeControllerKey,
                    keyCode: input.keyCode,
                    flags: input.flags
                ) {
                    if let key = self.activeControllerKey {
                        self.applyResponseToStoredClient(controllerKey: key, resp: resp)
                    }
                    self.presentModeChangeFeedback(resp: resp, controllerKey: self.activeControllerKey)
                }
            }
        }

        DistributedNotificationCenter.default().addObserver(
            forName: NSNotification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String),
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.syncMenuBarEnBadge()
            }
        }
    }

    public nonisolated static func isChimeSelectedInTIS() -> Bool {
        guard let src = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
              let ptr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID)
        else {
            return false
        }
        let srcId = Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
        return srcId.hasPrefix("app.tyrchen.inputmethod.Chime")
    }

    /// Returns the user's current ASCII-capable keyboard layout identifier (e.g.,
    /// `com.apple.keylayout.ABC` / `com.apple.keylayout.US` / Dvorak), falling back to ABC.
    /// Overriding the IMK client's underlying keyboard layout ensures non-native shortcut systems
    /// (such as Qt/Telegram's `Cmd+W`) always resolve ASCII key equivalents cleanly under Chime.
    public nonisolated static func preferredAsciiKeyboardLayoutID() -> String {
        if let src = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue(),
           let ptr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID)
        {
            let layoutId = Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
            if !layoutId.isEmpty {
                return layoutId
            }
        }
        return "com.apple.keylayout.ABC"
    }

    public nonisolated static func overrideAsciiKeyboardLayout(for client: Any?) {
        guard let textClient = client as? IMKTextInput else { return }
        textClient.overrideKeyboard(withKeyboardNamed: preferredAsciiKeyboardLayoutID())
    }

    public func syncMenuBarEnBadge() {
        let shouldShow = inlineEnglishModeGlobal && Self.isChimeSelectedInTIS()
        if shouldShow {
            if enStatusItem == nil {
                let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
                if let btn = item.button {
                    btn.title = "En"
                    btn.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .semibold)
                    btn.toolTip = "Chime 当前处于英文输入模式（按 Shift 或点击切回中文）"
                    btn.target = self
                    btn.action = #selector(handleEnStatusBadgeClick(_:))
                }
                enStatusItem = item
            }
        } else if let item = enStatusItem {
            NSStatusBar.system.removeStatusItem(item)
            enStatusItem = nil
        }
    }

    @objc private func handleEnStatusBadgeClick(_ sender: Any?) {
        let resp = toggleEnglish(controllerKey: activeControllerKey)
        if let key = activeControllerKey {
            applyResponseToStoredClient(controllerKey: key, resp: resp)
        }
        presentModeChangeFeedback(resp: resp, controllerKey: activeControllerKey)
    }

    public func presentModeChangeFeedback(
        resp: ChimeResponse,
        controllerKey: ObjectIdentifier?,
        preferredRect: NSRect? = nil
    ) {
        syncMenuBarEnBadge()
        guard resp.show_status_toast else { return }
        let rect = preferredRect
            ?? CandidatePanel.shared.activeAnchorCaret
            ?? liveCaretOrMouseRect(for: controllerKey)
        StatusToastPanel.shared.show(
            badge: resp.inline_english_mode ? "En" : "中",
            caretRect: rect
        )
    }

    /// Queries a validated screen-space caret rectangle from an `IMKTextInput` client, preferring
    /// the start of the active marked preedit (so multi-line wrapping & Electron editors stay rock
    /// solid) and rejecting degenerate `(0, 0)` or out-of-bounds heights.
    public nonisolated static func queryValidatedCaretRect(from client: IMKTextInput) -> NSRect? {
        var indices: [Int] = []
        let marked = client.markedRange()
        if marked.location != NSNotFound && marked.length > 0 {
            indices.append(marked.location)
        }
        let sel = client.selectedRange()
        if sel.location != NSNotFound {
            indices.append(sel.location)
        }
        if !indices.contains(0) {
            indices.append(0)
        }

        for idx in indices {
            var lineRect = NSRect.zero
            client.attributes(forCharacterIndex: idx, lineHeightRectangle: &lineRect)
            let ok = MainActor.assumeIsolated {
                Self.isPlausibleCaretRect(lineRect)
            }
            if ok {
                return lineRect
            }
        }
        return nil
    }

    private static func isPlausibleCaretRect(_ rect: NSRect) -> Bool {
        guard rect.origin.x.isFinite && rect.origin.y.isFinite
            && rect.size.width.isFinite && rect.size.height.isFinite
        else {
            return false
        }
        if rect.origin.x == 0 && rect.origin.y == 0 {
            return false
        }
        if rect.size.height < 4.0 || rect.size.height > 120.0 {
            return false
        }
        return NSScreen.screens.contains(where: { screen in
            screen.frame.insetBy(dx: -40, dy: -40).contains(rect.origin)
        })
    }

    public func liveCaretOrMouseRect(for controllerKey: ObjectIdentifier?) -> NSRect {
        if let activeAnchor = CandidatePanel.shared.activeAnchorCaret {
            return activeAnchor
        }
        if let key = controllerKey ?? activeControllerKey, let slot = slots[key] {
            if let client = slot.lastClientObject as? IMKTextInput,
               let live = Self.queryValidatedCaretRect(from: client)
            {
                return live
            }
            if slot.hasObservedCaret && Self.isPlausibleCaretRect(slot.lastCaretRect) {
                return slot.lastCaretRect
            }
        }
        let mouse = NSEvent.mouseLocation
        return NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
    }

    public func isInlineEnglish(controllerKey: ObjectIdentifier?) -> Bool {
        inlineEnglishModeGlobal
    }

    /// Last config synchronized with the Rust engine.
    public var currentConfig: ChimeConfigDTO {
        cachedConfig
    }

    /// Snapshot of live client focus/caret signals used to verify that an editable text target
    /// (input box, textarea, editor, or terminal) is actually focused before starting voice dictation.
    public struct EditableVoiceTargetSnapshot: Sendable, Equatable {
        public let clientBundleId: String
        public let frontmostBundleId: String
        public let ownBundleId: String
        public let windowLevel: Int32
        public let normalWindowLevel: Int32
        public let hasLiveCaret: Bool
        public let hasValidRange: Bool
        public let ownFirstResponderEditable: Bool
        public let axBlockedRole: String?

        public init(
            clientBundleId: String,
            frontmostBundleId: String,
            ownBundleId: String,
            windowLevel: Int32,
            normalWindowLevel: Int32,
            hasLiveCaret: Bool,
            hasValidRange: Bool,
            ownFirstResponderEditable: Bool,
            axBlockedRole: String? = nil
        ) {
            self.clientBundleId = clientBundleId
            self.frontmostBundleId = frontmostBundleId
            self.ownBundleId = ownBundleId
            self.windowLevel = windowLevel
            self.normalWindowLevel = normalWindowLevel
            self.hasLiveCaret = hasLiveCaret
            self.hasValidRange = hasValidRange
            self.ownFirstResponderEditable = ownFirstResponderEditable
            self.axBlockedRole = axBlockedRole
        }
    }

    public enum EditableVoiceTargetDecision: Sendable, Equatable {
        case allow
        case block(reason: String)
    }

    private nonisolated static let knownTerminalBundles: Set<String> = [
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable",
        "dev.warp.Warp-Preview",
        "net.kovidgoyal.kitty",
        "org.alacritty",
        "com.github.wez.wezterm",
        "co.zeit.hyper",
        "org.tabby",
        "com.raphaelamorim.rio",
    ]

    private static let strictlyNonEditableAxRoles: Set<String> = [
        "AXButton",
        "AXCheckBox",
        "AXRadioButton",
        "AXPopUpButton",
        "AXMenuButton",
        "AXMenuItem",
        "AXSlider",
        "AXImage",
        "AXToolbar",
        "AXTabGroup",
        "AXSplitGroup",
        "AXOutline",
        "AXTable",
        "AXList",
        "AXRow",
        "AXCell",
        "AXScrollBar",
        "AXWindow",
        "AXSheet",
        "AXDrawer",
        "AXStaticText",
        "AXLink",
        "AXHeading",
        "AXIcon",
    ]

    public nonisolated static func isKnownTerminalBundle(_ bundleId: String) -> Bool {
        knownTerminalBundles.contains(bundleId)
    }

    /// Pure decision policy determining whether hold-to-talk voice dictation should activate.
    public nonisolated static func evaluateEditableVoiceTarget(
        _ snap: EditableVoiceTargetSnapshot
    ) -> EditableVoiceTargetDecision {
        if !snap.clientBundleId.isEmpty,
           !snap.frontmostBundleId.isEmpty,
           snap.clientBundleId != snap.frontmostBundleId,
           snap.windowLevel <= snap.normalWindowLevel
        {
            return .block(reason: "background_client:\(snap.clientBundleId)!=front:\(snap.frontmostBundleId)")
        }
        if !snap.ownBundleId.isEmpty,
           snap.clientBundleId == snap.ownBundleId,
           !snap.ownFirstResponderEditable
        {
            return .block(reason: "own_non_editable_window")
        }
        if let role = snap.axBlockedRole {
            return .block(reason: "ax_non_editable:\(role)")
        }
        if !snap.hasLiveCaret && !isKnownTerminalBundle(snap.clientBundleId) {
            return .block(reason: "no_live_caret")
        }
        if !snap.hasValidRange && !isKnownTerminalBundle(snap.clientBundleId) {
            return .block(reason: "no_valid_selection")
        }
        return .allow
    }

    /// Optional zero-prompt Accessibility check: only runs if Accessibility was already granted
    /// elsewhere (never triggers a system permission dialog). Returns a strictly non-editable role
    /// name when the focused native UI control clearly cannot accept text input.
    private static func nonEditableFocusedAxRoleIfTrusted() -> String? {
        guard AXIsProcessTrusted() else { return nil }
        let systemWide = AXUIElementCreateSystemWide()
        // Never allow a slow/frozen frontmost app's AX tree to stall `@MainActor` for 1.5-6.0s
        // during `Fn` hold-to-talk arming (`IMKServer Stall detected`).
        AXUIElementSetMessagingTimeout(systemWide, 0.03)
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            systemWide,
            kAXFocusedUIElementAttribute as CFString,
            &focusedRef
        ) == .success,
            let focusedRef,
            CFGetTypeID(focusedRef) == AXUIElementGetTypeID()
        else {
            return nil
        }
        let element = unsafeDowncast(focusedRef, to: AXUIElement.self)
        AXUIElementSetMessagingTimeout(element, 0.03)
        var editableRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, "AXEditable" as CFString, &editableRef) == .success,
           let editable = editableRef as? Bool,
           editable
        {
            return nil
        }
        var roleRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success,
              let role = roleRef as? String
        else {
            return nil
        }
        return strictlyNonEditableAxRoles.contains(role) ? role : nil
    }

    /// Currently focused text client targeted by hold-to-talk voice dictation.
    public func activeTextClient() -> (key: ObjectIdentifier, client: IMKTextInput)? {
        guard let key = activeControllerKey,
              let client = slots[key]?.lastClientObject as? IMKTextInput
        else {
            return nil
        }
        return (key, client)
    }

    /// Validates that the currently active IMK text client represents a live editable input field
    /// (not a stale background app, non-editable webpage body, Finder view, or settings toggle).
    public func editableVoiceClient() -> (
        target: (key: ObjectIdentifier, client: IMKTextInput, caret: NSRect)?,
        blockReason: String?
    ) {
        guard let active = activeTextClient() else {
            return (nil, "no_active_client")
        }
        let client = active.client
        let clientBundle = client.bundleIdentifier() ?? ""
        let frontBundle = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
        let ownBundle = Bundle.main.bundleIdentifier ?? ""
        let winLevel = Int32(client.windowLevel())
        let normalLevel = CGWindowLevelForKey(.normalWindow)
        let ownEditable: Bool = if let tv = NSApp.keyWindow?.firstResponder as? NSTextView {
            tv.isEditable
        } else {
            false
        }
        let liveCaret = Self.queryValidatedCaretRect(from: client)
        let sel = client.selectedRange()
        let marked = client.markedRange()
        let hasValidRange = (sel.location != NSNotFound) || (marked.location != NSNotFound)
        let axBlocked = Self.nonEditableFocusedAxRoleIfTrusted()

        let decision = Self.evaluateEditableVoiceTarget(
            EditableVoiceTargetSnapshot(
                clientBundleId: clientBundle,
                frontmostBundleId: frontBundle,
                ownBundleId: ownBundle,
                windowLevel: winLevel,
                normalWindowLevel: normalLevel,
                hasLiveCaret: liveCaret != nil,
                hasValidRange: hasValidRange,
                ownFirstResponderEditable: ownEditable,
                axBlockedRole: axBlocked
            )
        )
        switch decision {
        case .allow:
            if let caret = liveCaret {
                return ((active.key, client, caret), nil)
            }
            if Self.isKnownTerminalBundle(clientBundle) {
                let mouse = NSEvent.mouseLocation
                let fallbackCaret = NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
                return ((active.key, client, fallbackCaret), nil)
            }
            return (nil, "no_live_caret")
        case .block(let reason):
            return (nil, reason)
        }
    }

    /// Discards any in-progress Pinyin preedit before voice dictation takes over marked text.
    public func discardCompositionForVoice(controllerKey: ObjectIdentifier) {
        pollTasks.removeValue(forKey: controllerKey)?.cancel()
        reset(controllerKey: controllerKey)
        if hadMarkedPreedit(for: controllerKey),
           let client = slots[controllerKey]?.lastClientObject as? IMKTextInput
        {
            client.setMarkedText(
                "",
                selectionRange: NSRange(location: 0, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: 0)
            )
        }
        setHadMarkedPreedit(for: controllerKey, value: false)
    }

    /// Ingests sanitized, RAM-only live screen/window/clipboard text into the shared cross-modal
    /// entity bus feeding both Keyboard (Stage-1 + Route A) and Voice (`PhoneticRAG` + Pass 1).
    @discardableResult
    public func ingestLiveContextText(_ text: String) -> Int {
        guard let handle, !text.isEmpty else { return 0 }
        return text.withCString { cStr in
            Int(chime_ingest_live_context_text(handle, cStr))
        }
    }

    /// Samples frontmost app/window title (strictly async off-main) & newly updated non-concealed
    /// clipboard text into the shared live entity bus (strictly bypassed in secure password fields).
    public func refreshLiveContext(secureInput: Bool = false, force: Bool = false) {
        LiveContextExtractor.shared.sampleAndIngest(secureInput: secureInput, force: force) { [weak self] text in
            self?.ingestLiveContextText(text)
        }
    }

    /// Schedules a coalesced, non-blocking live context sample after IMK `activateServer` so tab
    /// switching in terminals/IDEs never performs re-entrant AX IPC on the main thread.
    public func scheduleLiveContextAfterActivation(secureInput: Bool = false) {
        LiveContextExtractor.shared.scheduleAfterActivation(secureInput: secureInput) { [weak self] text in
            self?.ingestLiveContextText(text)
        }
    }

    /// Read-only personal entity + focused document surrounding context + recent rolling context
    /// bias prompt for offline `Qwen3-ASR-0.6B`.
    public func voiceBiasPrompt(controllerKey: ObjectIdentifier?, surroundingText: String = "") -> String {
        guard let handle else { return "" }
        refreshLiveContext(secureInput: false, force: true)
        let sid = controllerKey.flatMap { slots[$0]?.sessionId } ?? 0
        let ptr: UnsafeMutablePointer<CChar>? = surroundingText.withCString { ctxC in
            chime_voice_bias_prompt(handle, sid, ctxC)
        }
        guard let ptr else { return "" }
        defer { chime_string_free(ptr) }
        return String(cString: ptr)
    }

    /// Applies user custom fillers and optional `BI-12L` contextual polishing to a finalized voice
    /// transcript before committing to the client app. When `nativeWritten` is true, legacy
    /// hardcoded filler-pruning heuristics are bypassed.
    public func polishVoiceTranscript(
        controllerKey: ObjectIdentifier?,
        transcript: String,
        nativeWritten: Bool = false
    ) -> String {
        guard let handle, !transcript.isEmpty else { return transcript }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        let ptr: UnsafeMutablePointer<CChar>? = transcript.withCString { cStr in
            chime_voice_polish_transcript(handle, sid, cStr, nativeWritten)
        }
        guard let ptr else { return transcript }
        defer { chime_string_free(ptr) }
        return String(cString: ptr)
    }

    /// Records a finalized voice commit into session rolling context & passive keyboard-retype
    /// correction tracking.
    public func recordVoiceCommit(controllerKey: ObjectIdentifier?, committed: String) {
        guard let handle, !committed.isEmpty else { return }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        committed.withCString { cStr in
            chime_voice_record_commit(handle, sid, cStr)
        }
    }

    /// Records an explicit voice repair (`[REPLACE]` or Selection-as-Replace) so the changed entity
    /// (`F1 -> Fn`, `机作 -> 基座`) is immediately promoted into personal context-biasing memory.
    public func recordVoiceCorrection(
        controllerKey: ObjectIdentifier?,
        oldText: String,
        newText: String
    ) {
        guard let handle, !oldText.isEmpty else { return }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        oldText.withCString { oldC in
            newText.withCString { newC in
                chime_voice_record_correction(handle, sid, oldC, newC)
            }
        }
    }

    /// Persists a structured flight-recorder voice debug event (`voice_debug_log` +
    /// `input_timeline`) into local SQLite (`user_store.db`).
    public func recordVoiceDebugEvent(
        controllerKey: ObjectIdentifier?,
        payloadJSON: String
    ) {
        guard let handle, !payloadJSON.isEmpty else { return }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        payloadJSON.withCString { cStr in
            chime_voice_record_debug_event(handle, sid, cStr)
        }
    }

    public func caretRect(for controllerKey: ObjectIdentifier) -> NSRect {
        liveCaretOrMouseRect(for: controllerKey)
    }

    public func hadMarkedPreedit(for controllerKey: ObjectIdentifier) -> Bool {
        slots[controllerKey]?.hadMarkedPreedit ?? false
    }

    public func setHadMarkedPreedit(for controllerKey: ObjectIdentifier, value: Bool) {
        if var slot = slots[controllerKey] {
            slot.hadMarkedPreedit = value
            slots[controllerKey] = slot
        }
    }

    public func ensureSlot(controllerKey: ObjectIdentifier, client: AnyObject?) {
        activeControllerKey = controllerKey
        if var existing = slots[controllerKey] {
            if let client {
                existing.lastClientObject = client
            }
            slots[controllerKey] = existing
            return
        }
        let bundleId = (client as? IMKTextInput)?.bundleIdentifier() ?? ""
        activate(controllerKey: controllerKey, appBundleId: bundleId, client: client)
    }

    public func activate(controllerKey: ObjectIdentifier, appBundleId: String, client: AnyObject?) {
        activeControllerKey = controllerKey
        syncMenuBarEnBadge()
        if var existing = slots[controllerKey] {
            existing.lastClientObject = client
            slots[controllerKey] = existing
            return
        }
        guard let handle else { return }
        let sid = appBundleId.withCString { cStr in
            chime_session_create(handle, cStr)
        }
        let mouse = NSEvent.mouseLocation
        slots[controllerKey] = ControllerSlot(
            sessionId: sid,
            lastCaretRect: NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18),
            hasObservedCaret: false,
            hadMarkedPreedit: false,
            inInlineEnglishWord: false,
            lastClientObject: client
        )
    }

    public func deactivate(controllerKey: ObjectIdentifier) {
        ChimeVoiceController.shared.controllerDeactivated(controllerKey)
        pollTasks.removeValue(forKey: controllerKey)?.cancel()
        if activeControllerKey == controllerKey {
            activeControllerKey = nil
        }
        CandidatePanel.shared.hide()
        StatusToastPanel.shared.hide()
        syncMenuBarEnBadge()
        guard let slot = slots.removeValue(forKey: controllerKey), let handle, slot.sessionId != 0 else {
            return
        }
        chime_session_destroy(handle, slot.sessionId)
    }

    public func reset(controllerKey: ObjectIdentifier) {
        CandidatePanel.shared.hide()
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else { return }
        chime_reset_session(handle, slot.sessionId)
    }

    public func noteKeyActivityDuringShift() {
        keyOrMouseDuringShift = true
    }

    public func isMidInlineEnglishWord(controllerKey: ObjectIdentifier) -> Bool {
        slots[controllerKey]?.inInlineEnglishWord ?? false
    }

    public func setInInlineEnglishWord(controllerKey: ObjectIdentifier, value: Bool) {
        if var slot = slots[controllerKey] {
            slot.inInlineEnglishWord = value
            slots[controllerKey] = slot
        }
    }

    /// Tears down any active composition before passing a `Command` shortcut straight to the host.
    /// Returns `true` only if the caller must also clear marked text on the `IMKTextInput` client;
    /// when idle, performs ZERO IMK client IPC so non-native shortcut dispatchers (e.g. Qt/Telegram
    /// `Cmd+W`) receive the event untouched.
    public func clearActiveCompositionForShortcut(controllerKey: ObjectIdentifier) -> Bool {
        setInInlineEnglishWord(controllerKey: controllerKey, value: false)
        // Pure in-process Rust call (zero IMK IPC): clear stale `left_context` so Cmd+A/V/X/Z
        // never leaks a prior Chinese character into Pangu auto-spacing on the next English key.
        syncSurroundingContext(controllerKey: controllerKey, leftContext: "")
        let hadMarked = hadMarkedPreedit(for: controllerKey)
        let panelVisible = CandidatePanel.shared.isVisible
        guard hadMarked || panelVisible else { return false }
        reset(controllerKey: controllerKey)
        if hadMarked {
            setHadMarkedPreedit(for: controllerKey, value: false)
        }
        return hadMarked
    }

    public func commitComposition(controllerKey: ObjectIdentifier) {
        setInInlineEnglishWord(controllerKey: controllerKey, value: false)
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else { return }
        let rawPtr = chime_commit_composition(handle, slot.sessionId)
        let resp = decodeAndFree(rawPtr)
        if resp.candidates.isEmpty && resp.ghost_text.isEmpty {
            CandidatePanel.shared.hide()
        } else {
            CandidatePanel.shared.update(response: resp, caretRect: slot.lastCaretRect)
        }
    }

    public func syncSurroundingContext(
        controllerKey: ObjectIdentifier,
        leftContext: String,
        rightContext: String = ""
    ) {
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else { return }
        leftContext.withCString { leftPtr in
            rightContext.withCString { rightPtr in
                chime_sync_context_ex(handle, slot.sessionId, leftPtr, rightPtr)
            }
        }
        refreshLiveContext(secureInput: false, force: false)
    }

    public func registerClient(controllerKey: ObjectIdentifier, client: AnyObject) {
        if var slot = slots[controllerKey] {
            slot.lastClientObject = client
            slots[controllerKey] = slot
        }
    }

    /// Detects clean modifier taps (`both_shift`, `left_shift`, `right_shift`, `caps_lock`) across
    /// both `IMKInputController` and the global `.flagsChanged` monitor, deduplicating dual-delivered
    /// events and handling Carbon IPC events where `keyCode == 0` via NX device modifier flags!
    public func pollModifierToggle(
        controllerKey: ObjectIdentifier?,
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags
    ) -> ChimeResponse? {
        guard let handle else { return nil }
        let now = ProcessInfo.processInfo.systemUptime
        let rawFlags = flags.rawValue
        let cleanMask = flags.intersection(.deviceIndependentFlagsMask).rawValue
        // Deduplicate if both IMKInputController and global monitor deliver the same event
        // (comparing device-independent flags because IMK IPC often strips low device bits).
        if (now - lastProcessedFlagsUptime) < 0.055 && cleanMask == lastProcessedFlagsMask {
            return nil
        }
        lastProcessedFlagsUptime = now
        lastProcessedFlagsMask = cleanMask

        let toggleRule = cachedConfig.english_toggle_key
        if toggleRule == "none" {
            shiftDownUptime = nil
            return nil
        }

        let hasOtherMod = flags.contains(.command) || flags.contains(.control) || flags.contains(.option)
        if hasOtherMod {
            keyOrMouseDuringShift = true
            shiftDownUptime = nil
            return nil
        }

        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0

        if toggleRule == "caps_lock" {
            guard keyCode == 0x39 else { return nil }
            if (now - lastModeToggleUptime) < 0.15 { return nil }
            lastModeToggleUptime = now
            let resp = decodeAndFree(chime_toggle_english(handle, sid))
            inlineEnglishModeGlobal = resp.inline_english_mode
            return resp
        }

        // NX_DEVICELSHIFTKEYMASK = 0x02, NX_DEVICERSHIFTKEYMASK = 0x04
        let isLeftDeviceBit = (rawFlags & 0x0002) != 0
        let isRightDeviceBit = (rawFlags & 0x0004) != 0
        let shiftDown = flags.contains(.shift)

        if shiftDown {
            let detectedSide: UInt16 = if keyCode == 0x38 || isLeftDeviceBit {
                0x38
            } else if keyCode == 0x3C || isRightDeviceBit {
                0x3C
            } else {
                0
            }
            let allowed: Bool = switch toggleRule {
            case "left_shift":
                detectedSide == 0x38
            case "right_shift":
                detectedSide == 0x3C
            default:
                true
            }
            if allowed {
                shiftDownUptime = now
                shiftDownSide = detectedSide
                keyOrMouseDuringShift = false
            } else {
                shiftDownUptime = nil
                keyOrMouseDuringShift = true
            }
            return nil
        }

        // Shift was just released (`!shiftDown`)
        guard let downTs = shiftDownUptime else {
            return nil
        }
        let prevSide = shiftDownSide ?? 0
        shiftDownUptime = nil
        shiftDownSide = nil

        if keyCode != 0 && keyCode != 0xFFFF && keyCode != 0x38 && keyCode != 0x3C {
            return nil
        }
        if toggleRule == "left_shift" && keyCode == 0x3C && prevSide != 0x38 {
            return nil
        }
        if toggleRule == "right_shift" && keyCode == 0x38 && prevSide != 0x3C {
            return nil
        }

        let cleanTap = !keyOrMouseDuringShift && (now - downTs) < 0.35
        guard cleanTap else { return nil }
        // Hard 150ms toggle cooldown prevents double-firing across IMK + GlobalMonitor IPC.
        guard (now - lastModeToggleUptime) >= 0.15 else { return nil }
        lastModeToggleUptime = now

        let resp = decodeAndFree(chime_toggle_english(handle, sid))
        inlineEnglishModeGlobal = resp.inline_english_mode
        return resp
    }

    public func toggleEnglish(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        guard let handle else { return .unhandled }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        let resp = decodeAndFree(chime_toggle_english(handle, sid))
        inlineEnglishModeGlobal = resp.inline_english_mode
        syncMenuBarEnBadge()
        return resp
    }

    public func togglePunctuation(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        guard let handle else { return .unhandled }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        let rawPtr = chime_toggle_punctuation(handle, sid)
        return decodeAndFree(rawPtr)
    }

    public func togglePanguSpacing(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        guard let handle else { return .unhandled }
        let sid = (controllerKey ?? activeControllerKey).flatMap { slots[$0]?.sessionId } ?? 0
        let rawPtr = chime_toggle_pangu_spacing(handle, sid)
        return decodeAndFree(rawPtr)
    }

    @discardableResult
    public func toggleEnglishAutoCorrect() -> Bool {
        var cfg = getConfig() ?? .default
        cfg.english_auto_correct.toggle()
        _ = setConfig(cfg)
        return cfg.english_auto_correct
    }

    public func toggleGrid(controllerKey: ObjectIdentifier) -> ChimeResponse {
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else {
            return .unhandled
        }
        let rawPtr = chime_toggle_grid(handle, slot.sessionId)
        return decodeAndFree(rawPtr)
    }

    public func processKey(
        controllerKey: ObjectIdentifier,
        asciiChar: UInt8,
        keyCode: UInt16,
        shift: Bool,
        hasCommandOrCtrl: Bool,
        secureInput: Bool
    ) -> ChimeResponse {
        activeControllerKey = controllerKey
        keyOrMouseDuringShift = true
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else {
            return .unhandled
        }

        let spState = signposter.beginInterval("processKey")
        let rawPtr = chime_process_key(
            handle,
            slot.sessionId,
            asciiChar,
            keyCode,
            shift,
            hasCommandOrCtrl,
            secureInput
        )
        let resp = decodeAndFree(rawPtr)
        signposter.endInterval("processKey", spState)
        inlineEnglishModeGlobal = resp.inline_english_mode
        syncMenuBarEnBadge()
        if !resp.candidates.isEmpty || (!resp.committed_text.isEmpty && resp.ghost_text.isEmpty) {
            scheduleAsyncRerankPoll(controllerKey: controllerKey, sessionId: slot.sessionId)
        }
        return resp
    }

    public func selectCandidateFromPanel(controllerKey: ObjectIdentifier, index: Int) -> ChimeResponse {
        pollTasks[controllerKey]?.cancel()
        pollTasks[controllerKey] = nil
        guard let slot = slots[controllerKey], let handle, slot.sessionId != 0 else {
            return .unhandled
        }
        let rawPtr = chime_select_candidate(handle, slot.sessionId, index)
        let resp = decodeAndFree(rawPtr)
        if !resp.committed_text.isEmpty && resp.ghost_text.isEmpty {
            scheduleAsyncRerankPoll(controllerKey: controllerKey, sessionId: slot.sessionId)
        }
        return resp
    }

    public func updateCandidatePanel(
        controllerKey: ObjectIdentifier,
        response: ChimeResponse,
        observedCaretRect: NSRect?
    ) {
        let spState = signposter.beginInterval("updateCandidatePanel")
        defer { signposter.endInterval("updateCandidatePanel", spState) }
        var caret = NSRect(x: 480, y: 360, width: 1, height: 18)
        if var slot = slots[controllerKey] {
            if let observedCaretRect {
                slot.lastCaretRect = observedCaretRect
                slot.hasObservedCaret = true
                slots[controllerKey] = slot
            }
            caret = slot.lastCaretRect
        }
        CandidatePanel.shared.update(response: response, caretRect: caret)
    }

    public func recordObservedCaretRect(controllerKey: ObjectIdentifier, rect: NSRect?) {
        guard let rect, var slot = slots[controllerKey] else { return }
        slot.lastCaretRect = rect
        slot.hasObservedCaret = true
        slots[controllerKey] = slot
    }

    /// Share the marked-text lifecycle between keyboard and candidate-panel selection.
    func nextMarkUpdate(controllerKey: ObjectIdentifier, resp: ChimeResponse) -> ClientMarkUpdate {
        let update = ClientMarkUpdate(previouslyMarked: hadMarkedPreedit(for: controllerKey),
                                      committed: resp.committed_text, preedit: resp.preedit_text)
        setHadMarkedPreedit(for: controllerKey, value: !resp.preedit_text.isEmpty)
        return update
    }

    public func applyResponseToStoredClient(controllerKey: ObjectIdentifier, resp: ChimeResponse) {
        guard let slot = slots[controllerKey], let client = slot.lastClientObject as? IMKTextInput else {
            return
        }
        if !resp.committed_text.isEmpty {
            client.insertText(
                resp.committed_text,
                replacementRange: NSRange(location: NSNotFound, length: 0)
            )
        }
        nextMarkUpdate(controllerKey: controllerKey, resp: resp).apply(to: client)
        if resp.candidates.isEmpty && resp.ghost_text.isEmpty {
            CandidatePanel.shared.hide()
        } else {
            CandidatePanel.shared.update(response: resp, caretRect: slot.lastCaretRect)
        }
    }

    public func getConfig() -> ChimeConfigDTO? {
        guard let handle else { return nil }
        let rawPtr = chime_get_config_json(handle)
        return decodeGenericAndFree(rawPtr, as: ChimeConfigDTO.self)
    }

    @discardableResult
    public func setConfig(_ config: ChimeConfigDTO) -> Bool {
        guard let handle,
              let data = try? encoder.encode(config),
              let jsonStr = String(data: data, encoding: .utf8)
        else {
            return false
        }
        let ok = jsonStr.withCString { cStr in
            chime_set_config_json(handle, cStr)
        }
        if ok {
            cachedConfig = config
            ChimeNetworkProxy.setProxyURL(config.network_proxy)
            CandidatePanel.shared.applyTheme(id: config.candidate_theme)
            StatusToastPanel.shared.applyTheme(id: config.candidate_theme)
            let idleSecs = config.voice.effectiveIdleTimeoutSecs
            ChimeVoiceController.shared.syncIdleTimeout(idleSecs)
            RewriteManager.shared.syncIdleTimeout(idleSecs)
        }
        return ok
    }

    public func getStatus() -> ChimeStatusDTO? {
        guard let handle else { return nil }
        let rawPtr = chime_get_status_json(handle)
        return decodeGenericAndFree(rawPtr, as: ChimeStatusDTO.self)
    }

    public func importAsset(url: URL) -> Int64 {
        guard let handle else { return -1 }
        return url.path.withCString { cStr in
            chime_import_asset(handle, cStr)
        }
    }

    @discardableResult
    public func removePack(id: String) -> Bool {
        guard let handle else { return false }
        return id.withCString { cStr in
            chime_remove_pack(handle, cStr)
        }
    }

    public func reloadAssets() {
        guard let handle else { return }
        chime_reload_assets(handle)
        if let cfg = getConfig() {
            cachedConfig = cfg
            ChimeNetworkProxy.setProxyURL(cfg.network_proxy)
            CandidatePanel.shared.applyTheme(id: cfg.candidate_theme)
            StatusToastPanel.shared.applyTheme(id: cfg.candidate_theme)
            let idleSecs = cfg.voice.effectiveIdleTimeoutSecs
            ChimeVoiceController.shared.syncIdleTimeout(idleSecs)
            RewriteManager.shared.syncIdleTimeout(idleSecs)
        }
    }

    public func clearUserHabits() {
        guard let handle else { return }
        chime_clear_user_habits(handle)
    }

    public struct UserSyncImportReport: Decodable, Sendable {
        public let habits_merged: Int
        public let bigrams_merged: Int
        public let app_affinity_merged: Int
        public let negative_feedback_merged: Int
        public let total_habits: Int
    }

    public func exportUserSyncData() -> Data? {
        guard let handle, let rawPtr = chime_export_user_sync_json(handle) else { return nil }
        defer { chime_string_free(rawPtr) }
        return String(cString: rawPtr).data(using: .utf8)
    }

    public func importUserSyncData(_ data: Data) -> UserSyncImportReport? {
        guard let handle, let jsonStr = String(data: data, encoding: .utf8) else { return nil }
        let rawPtr: UnsafeMutablePointer<CChar>? = jsonStr.withCString { ptr in
            chime_import_user_sync_json(handle, ptr)
        }
        guard let rawPtr else { return nil }
        defer { chime_string_free(rawPtr) }
        guard let respData = String(cString: rawPtr).data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(UserSyncImportReport.self, from: respData)
    }

    /// Immediately drains ready async results when woken by the GPU worker push callback
    /// (`clade:RFC-64` M4.2), eliminating fixed polling jitter on the common path.
    func handleAsyncWakeFromWorker() {
        guard let handle, let key = activeControllerKey, let slot = slots[key], slot.sessionId != 0 else {
            return
        }
        if let rawPtr = chime_poll_async_rerank(handle, slot.sessionId) {
            let updated = decodeAndFree(rawPtr)
            if !updated.candidates.isEmpty || !updated.ghost_text.isEmpty {
                let spState = signposter.beginInterval("asyncPanelUpdate")
                CandidatePanel.shared.update(
                    response: updated,
                    caretRect: slot.lastCaretRect,
                    preservePosition: true
                )
                signposter.endInterval("asyncPanelUpdate", spState)
            }
            if !chime_has_pending_async_work(handle, slot.sessionId) {
                pollTasks[key]?.cancel()
                pollTasks[key] = nil
            }
        }
    }

    private func scheduleAsyncRerankPoll(controllerKey: ObjectIdentifier, sessionId: UInt64) {
        pollTasks[controllerKey]?.cancel()
        pollTasks[controllerKey] = Task { @MainActor [weak self] in
            // Low-frequency fallback safety net behind the GPU worker push-wake callback
            // (`clade:RFC-64` M4.2): catches any rare coalesced wake across Phase-1 & Phase-2.
            for delayMs in [60, 140, 220] {
                try? await Task.sleep(for: .milliseconds(delayMs))
                if Task.isCancelled { return }
                guard let self, let handle = self.handle, let slot = self.slots[controllerKey], slot.sessionId == sessionId else {
                    return
                }
                if let rawPtr = chime_poll_async_rerank(handle, sessionId) {
                    let updated = self.decodeAndFree(rawPtr)
                    if !updated.candidates.isEmpty || !updated.ghost_text.isEmpty {
                        CandidatePanel.shared.update(
                            response: updated,
                            caretRect: slot.lastCaretRect,
                            preservePosition: true
                        )
                    }
                    if !chime_has_pending_async_work(handle, sessionId) {
                        return
                    }
                }
            }
        }
    }

    private func decodeAndFree(_ rawPtr: UnsafeMutablePointer<CChar>?) -> ChimeResponse {
        decodeGenericAndFree(rawPtr, as: ChimeResponse.self) ?? .unhandled
    }

    private func decodeGenericAndFree<T: Decodable>(_ rawPtr: UnsafeMutablePointer<CChar>?, as type: T.Type) -> T? {
        guard let rawPtr else { return nil }
        defer { chime_string_free(rawPtr) }
        let jsonStr = String(cString: rawPtr)
        guard let data = jsonStr.data(using: .utf8) else { return nil }
        return try? decoder.decode(type, from: data)
    }
}
