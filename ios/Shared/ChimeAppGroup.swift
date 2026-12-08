import Foundation

/// Shared App Group storage, settings, atomic voice-handoff IPC, and Darwin notifications
/// connecting `Chime.app` (host app) and `ChimeKeyboard.appex` (pure UIKit keyboard extension).
public enum ChimeAppGroup {
    public static let identifier = "group.app.tyrchen.chime"
    public static let voiceReadyNotificationName = "group.app.tyrchen.chime.voiceReady"
    public static let settingsChangedNotificationName = "group.app.tyrchen.chime.settingsChanged"
    public static let habitsSyncedNotificationName = "group.app.tyrchen.chime.habitsSynced"
    public static let habitsDirtyNotificationName = "group.app.tyrchen.chime.habitsDirty"
    public static let voiceBgStartNotificationName = "group.app.tyrchen.chime.voiceBgStart"
    public static let voiceBgStopNotificationName = "group.app.tyrchen.chime.voiceBgStop"
    public static let voiceBgCancelNotificationName = "group.app.tyrchen.chime.voiceBgCancel"
    public static let voiceBgStateChangedNotificationName = "group.app.tyrchen.chime.voiceBgStateChanged"
    public static let dictateURL = URL(string: "chime://dictate")!
    public static let dictateKeepaliveURL = URL(string: "chime://dictate?mode=keepalive")!

    /// Shared App Group container URL when entitlements + Full Access permit access.
    public static var containerURL: URL? {
        FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: identifier)
    }

    /// Writable data directory for `ChimeEngine` (`config.toml`, `user_store.db`, `dicts/`).
    /// Falls back to the process's own Application Support directory when Full Access is disabled
    /// so offline Pinyin/Shuangpin works with zero network and zero Full Access!
    public static func resolvedEngineDataDirectory() -> URL {
        let fm = FileManager.default
        if let groupRoot = containerURL {
            let candidate = groupRoot.appendingPathComponent("ChimeData", isDirectory: true)
            if ensureWritableDirectory(candidate, fileManager: fm) {
                return candidate
            }
        }
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.temporaryDirectory
        let fallback = appSupport.appendingPathComponent("ChimeData", isDirectory: true)
        _ = ensureWritableDirectory(fallback, fileManager: fm)
        return fallback
    }

    /// Directory inside App Group storing optional on-demand voice weights (`0 bytes` by default).
    public static func voiceModelsDirectory() -> URL? {
        guard let root = containerURL else { return nil }
        let dir = root.appendingPathComponent("voice-models", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    /// Directory for the active `Qwen3-ASR-0.6B` voice pack inside `voice-models/`.
    public static func activeVoicePackDirectory() -> URL? {
        voiceModelsDirectory()?.appendingPathComponent("qwen3-asr-0.6b-a4e8d4-g64", isDirectory: true)
    }

    /// Atomic JSON file carrying finalized voice dictation text from `Chime.app` to `ChimeKeyboard`.
    public static func voiceHandoffFileURL() -> URL? {
        containerURL?.appendingPathComponent("voice-handoff.json", isDirectory: false)
    }

    /// Atomic JSON file carrying live Mode B background voice session state & audio level.
    public static func voiceBackgroundStateFileURL() -> URL? {
        containerURL?.appendingPathComponent("voice-bg-state.json", isDirectory: false)
    }

    public static var sharedDefaults: UserDefaults {
        UserDefaults(suiteName: identifier) ?? .standard
    }

    private static func ensureWritableDirectory(_ url: URL, fileManager: FileManager) -> Bool {
        do {
            try fileManager.createDirectory(at: url, withIntermediateDirectories: true)
            let probe = url.appendingPathComponent(".write-probe-\(UUID().uuidString)")
            try Data().write(to: probe, options: .atomic)
            try? fileManager.removeItem(at: probe)
            return true
        } catch {
            return false
        }
    }
}

/// Pinyin / Shuangpin keyboard scheme synchronized with Rust `ShuangpinScheme`.
public enum ChimePinyinScheme: String, CaseIterable, Codable, Sendable, Identifiable {
    case full
    case xiaohe
    case ziranma
    case microsoft

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .full: return "全拼"
        case .xiaohe: return "小鹤双拼"
        case .ziranma: return "自然码双拼"
        case .microsoft: return "微软双拼"
        }
    }
}

/// On-device offline voice recognition engine strategy (`v2` dual-tier architecture).
public enum ChimeVoiceEngineMode: String, CaseIterable, Codable, Sendable, Identifiable {
    /// Default: Apple on-device streaming speech recognition (0 MB download, instant in-context
    /// background support) + Chime offline filler/punctuation polisher.
    case appleOnDevice
    /// Optional Pro mode: Chime Qwen3-ASR-0.6B on foreground Metal GPU for heavy bilingual dictation,
    /// falling back to Apple on-device streaming when invoked in background inside other apps.
    case qwen3Pro

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .appleOnDevice: return "极速端侧流式（免下载）"
        case .qwen3Pro: return "Chime 双语增强（需下载模型）"
        }
    }

    public var subtitle: String {
        switch self {
        case .appleOnDevice:
            return "零下载即开即用，支持微信内原地实时出字与自动口癖清理"
        case .qwen3Pro:
            return "前台大屏启用 Qwen3-ASR 离线双语精修，后台原地听写自动使用极速流式"
        }
    }
}

/// One-handed portrait keyboard dock alignment for large iPhones.
public enum ChimeOneHandedMode: String, CaseIterable, Codable, Sendable, Identifiable {
    case off
    case left
    case right

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .off: return "关闭（全宽）"
        case .left: return "靠左单手"
        case .right: return "靠右单手"
        }
    }
}

/// Shared keyboard & voice preferences synchronized via App Group `UserDefaults`.
public struct ChimeSharedSettings: Codable, Equatable, Sendable {
    public var schemaVersion: Int = 2
    public var scheme: ChimePinyinScheme = .full
    /// Standard Pinyin defaults: ALL fuzzy rules OFF by default so lattice search stays razor-fast
    /// and never pollutes exact candidates with homophone noise.
    public var fuzzyZzh: Bool = false
    public var fuzzyCch: Bool = false
    public var fuzzySsh: Bool = false
    public var fuzzyNl: Bool = false
    public var fuzzyFh: Bool = false
    public var fuzzyRl: Bool = false
    public var fuzzyAnAng: Bool = false
    public var fuzzyEnEng: Bool = false
    public var fuzzyInIng: Bool = false
    public var fuzzyIanIang: Bool = false
    public var fuzzyUanUang: Bool = false
    public var panguSpacing: Bool = true
    public var chinesePunctuation: Bool = true
    public var emojiSuggestions: Bool = true
    public var kaomojiSuggestions: Bool = false
    public var hapticsEnabled: Bool = true
    public var swipeUpNumbers: Bool = true
    public var swipeUpSymbols: Bool = true
    public var autoPairBrackets: Bool = true
    public var oneHandedMode: ChimeOneHandedMode = .off
    public var clipboardQuickPaste: Bool = true
    public var voiceEnabled: Bool = true
    public var voiceEngineMode: ChimeVoiceEngineMode = .appleOnDevice
    public var voiceOutputStyle: String = "light_clean"

    private static let storageKey = "chime.shared.settings.v1"

    public init() {}

    private enum CodingKeys: String, CodingKey {
        case schemaVersion, scheme
        case fuzzyZzh, fuzzyCch, fuzzySsh, fuzzyNl, fuzzyFh, fuzzyRl
        case fuzzyAnAng, fuzzyEnEng, fuzzyInIng, fuzzyIanIang, fuzzyUanUang
        case panguSpacing, chinesePunctuation, emojiSuggestions, kaomojiSuggestions
        case hapticsEnabled, swipeUpNumbers, swipeUpSymbols, autoPairBrackets, oneHandedMode, clipboardQuickPaste
        case voiceEnabled, voiceEngineMode, voiceOutputStyle
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let ver = (try? c.decode(Int.self, forKey: .schemaVersion)) ?? 1
        self.scheme = (try? c.decode(ChimePinyinScheme.self, forKey: .scheme)) ?? .full
        self.panguSpacing = (try? c.decode(Bool.self, forKey: .panguSpacing)) ?? true
        self.chinesePunctuation = (try? c.decode(Bool.self, forKey: .chinesePunctuation)) ?? true
        self.emojiSuggestions = (try? c.decode(Bool.self, forKey: .emojiSuggestions)) ?? true
        self.kaomojiSuggestions = (try? c.decode(Bool.self, forKey: .kaomojiSuggestions)) ?? false
        self.hapticsEnabled = (try? c.decode(Bool.self, forKey: .hapticsEnabled)) ?? true
        self.swipeUpNumbers = (try? c.decode(Bool.self, forKey: .swipeUpNumbers)) ?? true
        self.swipeUpSymbols = (try? c.decode(Bool.self, forKey: .swipeUpSymbols)) ?? true
        self.autoPairBrackets = (try? c.decode(Bool.self, forKey: .autoPairBrackets)) ?? true
        self.oneHandedMode = (try? c.decode(ChimeOneHandedMode.self, forKey: .oneHandedMode)) ?? .off
        self.clipboardQuickPaste = (try? c.decode(Bool.self, forKey: .clipboardQuickPaste)) ?? true
        self.voiceOutputStyle = (try? c.decode(String.self, forKey: .voiceOutputStyle)) ?? "light_clean"
        self.voiceEngineMode = (try? c.decode(ChimeVoiceEngineMode.self, forKey: .voiceEngineMode)) ?? .appleOnDevice

        if ver < 2 {
            // One-time v1 -> v2 migration: v1 mistakenly shipped with 8 fuzzy pairs ON and voice OFF.
            self.schemaVersion = 2
            self.fuzzyZzh = false
            self.fuzzyCch = false
            self.fuzzySsh = false
            self.fuzzyNl = false
            self.fuzzyFh = false
            self.fuzzyRl = false
            self.fuzzyAnAng = false
            self.fuzzyEnEng = false
            self.fuzzyInIng = false
            self.fuzzyIanIang = false
            self.fuzzyUanUang = false
            self.voiceEnabled = true
        } else {
            self.schemaVersion = ver
            self.fuzzyZzh = (try? c.decode(Bool.self, forKey: .fuzzyZzh)) ?? false
            self.fuzzyCch = (try? c.decode(Bool.self, forKey: .fuzzyCch)) ?? false
            self.fuzzySsh = (try? c.decode(Bool.self, forKey: .fuzzySsh)) ?? false
            self.fuzzyNl = (try? c.decode(Bool.self, forKey: .fuzzyNl)) ?? false
            self.fuzzyFh = (try? c.decode(Bool.self, forKey: .fuzzyFh)) ?? false
            self.fuzzyRl = (try? c.decode(Bool.self, forKey: .fuzzyRl)) ?? false
            self.fuzzyAnAng = (try? c.decode(Bool.self, forKey: .fuzzyAnAng)) ?? false
            self.fuzzyEnEng = (try? c.decode(Bool.self, forKey: .fuzzyEnEng)) ?? false
            self.fuzzyInIng = (try? c.decode(Bool.self, forKey: .fuzzyInIng)) ?? false
            self.fuzzyIanIang = (try? c.decode(Bool.self, forKey: .fuzzyIanIang)) ?? false
            self.fuzzyUanUang = (try? c.decode(Bool.self, forKey: .fuzzyUanUang)) ?? false
            self.voiceEnabled = (try? c.decode(Bool.self, forKey: .voiceEnabled)) ?? true
        }
    }

    public static func load() -> ChimeSharedSettings {
        guard let data = ChimeAppGroup.sharedDefaults.data(forKey: storageKey),
              let decoded = try? JSONDecoder().decode(ChimeSharedSettings.self, from: data)
        else {
            return ChimeSharedSettings()
        }
        return decoded
    }

    public func save() {
        var copy = self
        copy.schemaVersion = 2
        guard let data = try? JSONEncoder().encode(copy) else { return }
        let defaults = ChimeAppGroup.sharedDefaults
        defaults.set(data, forKey: Self.storageKey)
        defaults.synchronize()
        ChimeDarwinNotifier.post(ChimeAppGroup.settingsChangedNotificationName)
    }
}

/// Atomic cross-process handoff payload for offline voice dictation (`DES-359 §5.2`).
public struct VoiceHandoffPayload: Codable, Equatable, Sendable {
    public let utteranceID: String
    public let finalText: String
    public let timestamp: TimeInterval
    public var consumed: Bool

    enum CodingKeys: String, CodingKey {
        case utteranceID = "utterance_id"
        case finalText = "final_text"
        case timestamp
        case consumed
    }

    public init(
        utteranceID: String = UUID().uuidString,
        finalText: String,
        timestamp: TimeInterval = Date().timeIntervalSince1970,
        consumed: Bool = false
    ) {
        self.utteranceID = utteranceID
        self.finalText = finalText
        self.timestamp = timestamp
        self.consumed = consumed
    }
}

/// Atomic reader/writer for `voice-handoff.json` in the App Group shared container.
public enum VoiceHandoffStore {
    /// Maximum age (seconds) of an unconsumed voice dictation before it expires automatically.
    public static let maxAgeSeconds: TimeInterval = 180

    @discardableResult
    public static func write(finalText: String) -> Bool {
        let trimmed = finalText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let url = ChimeAppGroup.voiceHandoffFileURL() else {
            return false
        }
        let payload = VoiceHandoffPayload(finalText: trimmed)
        do {
            let data = try JSONEncoder().encode(payload)
            try data.write(to: url, options: .atomic)
            ChimeDarwinNotifier.post(ChimeAppGroup.voiceReadyNotificationName)
            return true
        } catch {
            return false
        }
    }

    /// Reads an unconsumed, non-expired handoff payload and immediately deletes the file to avoid
    /// leaving sensitive spoken text on disk (`DES-359 §5.2`).
    public static func consumePending() -> VoiceHandoffPayload? {
        guard let url = ChimeAppGroup.voiceHandoffFileURL(),
              FileManager.default.fileExists(atPath: url.path)
        else {
            return nil
        }
        defer { clear() }
        guard let data = try? Data(contentsOf: url),
              let payload = try? JSONDecoder().decode(VoiceHandoffPayload.self, from: data),
              !payload.consumed,
              !payload.finalText.isEmpty
        else {
            return nil
        }
        let age = Date().timeIntervalSince1970 - payload.timestamp
        guard age >= -5 && age <= maxAgeSeconds else {
            return nil
        }
        return payload
    }

    public static func peekPending() -> VoiceHandoffPayload? {
        guard let url = ChimeAppGroup.voiceHandoffFileURL(),
              let data = try? Data(contentsOf: url),
              let payload = try? JSONDecoder().decode(VoiceHandoffPayload.self, from: data),
              !payload.consumed
        else {
            return nil
        }
        return payload
    }

    public static func clear() {
        guard let url = ChimeAppGroup.voiceHandoffFileURL() else { return }
        try? FileManager.default.removeItem(at: url)
    }
}

/// Cross-process live state shared between background `Chime.app` audio daemon and inline
/// `ChimeKeyboard.appex` voice overlay (`Mode B`: zero app-switching after one-time wake).
public struct VoiceBackgroundState: Codable, Equatable, Sendable {
    public enum Phase: String, Codable, Sendable {
        case inactive
        case standby
        case listening
        case decoding
        case error
    }

    public let phase: Phase
    public let heartbeatTimestamp: TimeInterval
    public let level: Float
    public let elapsedSeconds: Double
    public let partialText: String?
    public let errorMessage: String?

    public init(
        phase: Phase,
        heartbeatTimestamp: TimeInterval = Date().timeIntervalSince1970,
        level: Float = 0,
        elapsedSeconds: Double = 0,
        partialText: String? = nil,
        errorMessage: String? = nil
    ) {
        self.phase = phase
        self.heartbeatTimestamp = heartbeatTimestamp
        self.level = level
        self.elapsedSeconds = elapsedSeconds
        self.partialText = partialText
        self.errorMessage = errorMessage
    }
}

public enum VoiceBackgroundStateStore {
    public static let maxHeartbeatAgeSeconds: TimeInterval = 7.0

    public static func write(_ state: VoiceBackgroundState, notify: Bool = true) {
        guard let url = ChimeAppGroup.voiceBackgroundStateFileURL() else { return }
        if let data = try? JSONEncoder().encode(state) {
            try? data.write(to: url, options: .atomic)
            if notify {
                ChimeDarwinNotifier.post(ChimeAppGroup.voiceBgStateChangedNotificationName)
            }
        }
    }

    public static func read() -> VoiceBackgroundState? {
        guard let url = ChimeAppGroup.voiceBackgroundStateFileURL(),
              let data = try? Data(contentsOf: url),
              let state = try? JSONDecoder().decode(VoiceBackgroundState.self, from: data)
        else {
            return nil
        }
        return state
    }

    public static func isBackgroundSessionAlive() -> Bool {
        guard let state = read(), state.phase != .inactive else { return false }
        let age = Date().timeIntervalSince1970 - state.heartbeatTimestamp
        return age >= -5.0 && age <= maxHeartbeatAgeSeconds
    }
}

/// App-Group cached high-information personal entities exported from Rust `ChimeEngine`
/// (`user_store.db` + iCloud Mac sync) for zero-latency on-device `SFSpeechRecognizer` biasing.
public enum VoiceHotwordsStore {
    private static let storageKey = "chime.voice.personalHotwords.v1"

    public static func load() -> [String] {
        ChimeAppGroup.sharedDefaults.stringArray(forKey: storageKey) ?? []
    }

    public static func save(_ terms: [String]) {
        let cleaned = terms
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        let defaults = ChimeAppGroup.sharedDefaults
        defaults.set(Array(cleaned.prefix(100)), forKey: storageKey)
        defaults.synchronize()
    }
}

/// Lightweight wrapper around `CFNotificationCenterGetDarwinNotifyCenter` for cross-process IPC.
public final class ChimeDarwinNotifier {
    public static func post(_ name: String) {
        let center = CFNotificationCenterGetDarwinNotifyCenter()
        CFNotificationCenterPostNotification(
            center,
            CFNotificationName(name as CFString),
            nil,
            nil,
            true
        )
    }

    private let notificationName: String
    private let callback: @Sendable () -> Void

    public init(name: String, onNotify: @escaping @Sendable () -> Void) {
        self.notificationName = name
        self.callback = onNotify

        let observer = UnsafeMutableRawPointer(Unmanaged.passUnretained(self).toOpaque())
        let center = CFNotificationCenterGetDarwinNotifyCenter()
        CFNotificationCenterAddObserver(
            center,
            observer,
            { _, observerPtr, _, _, _ in
                guard let observerPtr else { return }
                let instance = Unmanaged<ChimeDarwinNotifier>.fromOpaque(observerPtr)
                    .takeUnretainedValue()
                instance.callback()
            },
            name as CFString,
            nil,
            .deliverImmediately
        )
    }

    deinit {
        let observer = UnsafeMutableRawPointer(Unmanaged.passUnretained(self).toOpaque())
        let center = CFNotificationCenterGetDarwinNotifyCenter()
        CFNotificationCenterRemoveObserver(
            center,
            observer,
            CFNotificationName(notificationName as CFString),
            nil
        )
    }
}
