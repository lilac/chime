import Foundation
#if canImport(ChimeVoice)
import ChimeVoice
#else
import ChimeIME
#endif

/// Decoded candidate returned by `chime-core` across the C FFI boundary.
public struct ChimeCandidate: Codable, Equatable, Sendable {
    public let text: String
    public let score: Float
    public let kind: String
    public let consumedBytes: Int

    enum CodingKeys: String, CodingKey {
        case text
        case score
        case kind
        case consumedBytes = "consumed_bytes"
    }
}

/// Synchronous keystroke response snapshot returned by `ChimeEngine`.
public struct ChimeEngineResponse: Codable, Equatable, Sendable {
    public let handled: Bool
    public let committedText: String
    public let preeditText: String
    public let candidates: [ChimeCandidate]
    public let highlightedIndex: Int
    public let pageIndex: Int
    public let totalPages: Int
    public let totalCandidates: Int
    public let candidateTones: [UInt8]
    public let inlineEnglishMode: Bool
    public let chinesePunctuation: Bool
    public let gridExpanded: Bool
    public let ghostText: String
    public let replacePrevChars: Int
    public let toastOverride: String
    public let generationID: UInt64

    enum CodingKeys: String, CodingKey {
        case handled
        case committedText = "committed_text"
        case preeditText = "preedit_text"
        case candidates
        case highlightedIndex = "highlighted_index"
        case pageIndex = "page_index"
        case totalPages = "total_pages"
        case totalCandidates = "total_candidates"
        case candidateTones = "candidate_tones"
        case inlineEnglishMode = "inline_english_mode"
        case chinesePunctuation = "chinese_punctuation"
        case gridExpanded = "grid_expanded"
        case ghostText = "ghost_text"
        case replacePrevChars = "replace_prev_chars"
        case toastOverride = "toast_override"
        case generationID = "generation_id"
    }

    public init(
        handled: Bool,
        committedText: String,
        preeditText: String,
        candidates: [ChimeCandidate],
        highlightedIndex: Int,
        pageIndex: Int,
        totalPages: Int,
        totalCandidates: Int? = nil,
        candidateTones: [UInt8] = [],
        inlineEnglishMode: Bool,
        chinesePunctuation: Bool,
        gridExpanded: Bool,
        ghostText: String,
        replacePrevChars: Int,
        toastOverride: String,
        generationID: UInt64
    ) {
        self.handled = handled
        self.committedText = committedText
        self.preeditText = preeditText
        self.candidates = candidates
        self.highlightedIndex = highlightedIndex
        self.pageIndex = pageIndex
        self.totalPages = totalPages
        self.totalCandidates = totalCandidates ?? candidates.count
        self.candidateTones = candidateTones
        self.inlineEnglishMode = inlineEnglishMode
        self.chinesePunctuation = chinesePunctuation
        self.gridExpanded = gridExpanded
        self.ghostText = ghostText
        self.replacePrevChars = replacePrevChars
        self.toastOverride = toastOverride
        self.generationID = generationID
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        handled = try c.decode(Bool.self, forKey: .handled)
        committedText = try c.decode(String.self, forKey: .committedText)
        preeditText = try c.decode(String.self, forKey: .preeditText)
        candidates = try c.decode([ChimeCandidate].self, forKey: .candidates)
        highlightedIndex = try c.decode(Int.self, forKey: .highlightedIndex)
        pageIndex = try c.decode(Int.self, forKey: .pageIndex)
        totalPages = try c.decode(Int.self, forKey: .totalPages)
        totalCandidates = try c.decodeIfPresent(Int.self, forKey: .totalCandidates) ?? candidates.count
        candidateTones = try c.decodeIfPresent([UInt8].self, forKey: .candidateTones) ?? []
        inlineEnglishMode = try c.decode(Bool.self, forKey: .inlineEnglishMode)
        chinesePunctuation = try c.decode(Bool.self, forKey: .chinesePunctuation)
        gridExpanded = try c.decode(Bool.self, forKey: .gridExpanded)
        ghostText = try c.decode(String.self, forKey: .ghostText)
        replacePrevChars = try c.decodeIfPresent(Int.self, forKey: .replacePrevChars) ?? 0
        toastOverride = try c.decodeIfPresent(String.self, forKey: .toastOverride) ?? ""
        generationID = try c.decode(UInt64.self, forKey: .generationID)
    }

    public static let empty = ChimeEngineResponse(
        handled: false,
        committedText: "",
        preeditText: "",
        candidates: [],
        highlightedIndex: 0,
        pageIndex: 0,
        totalPages: 0,
        totalCandidates: 0,
        inlineEnglishMode: false,
        chinesePunctuation: true,
        gridExpanded: false,
        ghostText: "",
        replacePrevChars: 0,
        toastOverride: "",
        generationID: 0
    )
}

/// Lazy slice of ranked candidates returned by `chime_candidates_slice` for native iOS continuous
/// horizontal and vertical candidate scrolling.
public struct ChimeCandidateSlice: Codable, Equatable, Sendable {
    public let offset: Int
    public let totalCandidates: Int
    public let candidates: [ChimeCandidate]
    public let candidateTones: [UInt8]

    enum CodingKeys: String, CodingKey {
        case offset
        case totalCandidates = "total_candidates"
        case candidates
        case candidateTones = "candidate_tones"
    }

    public init(
        offset: Int,
        totalCandidates: Int,
        candidates: [ChimeCandidate],
        candidateTones: [UInt8] = []
    ) {
        self.offset = offset
        self.totalCandidates = totalCandidates
        self.candidates = candidates
        self.candidateTones = candidateTones
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        offset = try c.decode(Int.self, forKey: .offset)
        totalCandidates = try c.decode(Int.self, forKey: .totalCandidates)
        candidates = try c.decode([ChimeCandidate].self, forKey: .candidates)
        candidateTones = try c.decodeIfPresent([UInt8].self, forKey: .candidateTones) ?? []
    }

    public static let empty = ChimeCandidateSlice(offset: 0, totalCandidates: 0, candidates: [], candidateTones: [])
}

/// Single 2D touchscreen neighbor key alternative passed to `chime_engine_key_with_neighbors_json`.
public struct ChimeTouchNeighbor: Encodable, Equatable, Sendable {
    public let key: String
    public let cost: Float

    public init(key: String, cost: Float) {
        self.key = key
        self.cost = cost
    }
}

/// Live engine diagnostic summary returned by `chime_get_status_json`.
public struct ChimeEngineStatus: Codable, Equatable, Sendable {
    public let scheme: String
    public let pinyinKeys: Int
    public let wordEntries: Int
    public let learnedHabits: Int

    enum CodingKeys: String, CodingKey {
        case scheme
        case pinyinKeys = "pinyin_keys"
        case wordEntries = "word_entries"
        case learnedHabits = "learned_habits"
    }
}

/// Summary returned after idempotently merging a `.chimesync` personal dictionary snapshot.
public struct ChimeUserSyncImportReport: Codable, Equatable, Sendable {
    public let habitsMerged: Int
    public let bigramsMerged: Int
    public let appAffinityMerged: Int
    public let negativeFeedbackMerged: Int
    public let totalHabits: Int

    enum CodingKeys: String, CodingKey {
        case habitsMerged = "habits_merged"
        case bigramsMerged = "bigrams_merged"
        case appAffinityMerged = "app_affinity_merged"
        case negativeFeedbackMerged = "negative_feedback_merged"
        case totalHabits = "total_habits"
    }
}

/// Main-actor safe Swift wrapper around `ChimeIME` (`libchime_ime_ios.a` — pure Rust, zero MLX/Metal).
@MainActor
public final class ChimeEngineBridge {
    private nonisolated(unsafe) var engine: OpaquePointer?
    private nonisolated(unsafe) var sessionID: UInt64 = 0
    private let decoder = JSONDecoder()
    private let encoder = JSONEncoder()

    public init(appBundleID: String = "app.tyrchen.chime.ios") {
        let dataDir = ChimeAppGroup.resolvedEngineDataDirectory()
        let resourcesDir = Self.resolveBundleResourcesDirectory()

        self.engine = dataDir.path.withCString { supportPtr in
            if let resPath = resourcesDir?.path {
                return resPath.withCString { resPtr in
                    chime_engine_new_with_dirs(supportPtr, resPtr)
                }
            } else {
                return chime_engine_new_with_dirs(supportPtr, nil)
            }
        }
        if self.engine == nil {
            self.engine = chime_engine_new()
        }
        if let engine = self.engine {
            self.sessionID = appBundleID.withCString { bundlePtr in
                chime_session_create(engine, bundlePtr)
            }
        }
        applySharedSettings(ChimeSharedSettings.load())
    }

    deinit {
        if let engine {
            if sessionID != 0 {
                chime_session_destroy(engine, sessionID)
            }
            chime_engine_free(engine)
        }
    }

    /// Resolves the directory containing `core.imedict` — checking App Group first (if accessible),
    /// then the app/extension bundle resources (works 100% offline WITHOUT Full Access!).
    private static func resolveBundleResourcesDirectory() -> URL? {
        let fm = FileManager.default
        if let groupDict = ChimeAppGroup.containerURL?
            .appendingPathComponent("ChimeData/dicts/core.imedict"),
           fm.fileExists(atPath: groupDict.path)
        {
            return groupDict.deletingLastPathComponent()
        }
        if let bundleRes = Bundle.main.resourceURL {
            let bundledDict = bundleRes.appendingPathComponent("core.imedict")
            if fm.fileExists(atPath: bundledDict.path) {
                return bundleRes
            }
        }
        // Host `Chime.app` shares the single bundled `core.imedict` inside `PlugIns/ChimeKeyboard.appex`
        // to avoid duplicating the 19 MB dictionary inside the `.ipa`.
        if let appexDir = Bundle.main.builtInPlugInsURL?.appendingPathComponent("ChimeKeyboard.appex") {
            let appexDict = appexDir.appendingPathComponent("core.imedict")
            if fm.fileExists(atPath: appexDict.path) {
                return appexDir
            }
        }
        return Bundle.main.resourceURL
    }

    /// Syncs `ChimeSharedSettings` into the live Rust `ChimeConfig` JSON.
    public func applySharedSettings(_ settings: ChimeSharedSettings) {
        guard let engine else { return }
        guard let rawPtr = chime_get_config_json(engine) else { return }
        defer { chime_string_free(rawPtr) }

        let jsonStr = String(cString: rawPtr)
        guard let data = jsonStr.data(using: .utf8),
              var dict = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else {
            return
        }

        dict["scheme"] = settings.scheme.rawValue
        dict["pangu_spacing"] = settings.panguSpacing
        dict["chinese_punctuation"] = settings.chinesePunctuation
        dict["emoji_suggestions"] = settings.emojiSuggestions
        dict["kaomoji_suggestions"] = settings.kaomojiSuggestions
        // Mobile candidate bar shows up to 9 items per page in horizontal scroll strip.
        dict["page_size"] = 9

        var fuzzy = (dict["fuzzy"] as? [String: Any]) ?? [:]
        fuzzy["z_zh"] = settings.fuzzyZzh
        fuzzy["c_ch"] = settings.fuzzyCch
        fuzzy["s_sh"] = settings.fuzzySsh
        fuzzy["n_l"] = settings.fuzzyNl
        fuzzy["f_h"] = settings.fuzzyFh
        fuzzy["r_l"] = settings.fuzzyRl
        fuzzy["an_ang"] = settings.fuzzyAnAng
        fuzzy["en_eng"] = settings.fuzzyEnEng
        fuzzy["in_ing"] = settings.fuzzyInIng
        fuzzy["ian_iang"] = settings.fuzzyIanIang
        fuzzy["uan_uang"] = settings.fuzzyUanUang
        dict["fuzzy"] = fuzzy

        var voice = (dict["voice"] as? [String: Any]) ?? [:]
        voice["enabled"] = settings.voiceEnabled
        voice["output_style"] = settings.voiceOutputStyle
        dict["voice"] = voice

        guard let updatedData = try? JSONSerialization.data(withJSONObject: dict),
              let updatedJSON = String(data: updatedData, encoding: .utf8)
        else {
            return
        }
        _ = updatedJSON.withCString { ptr in
            chime_set_config_json(engine, ptr)
        }
    }

    public func syncContext(_ surroundingLeft: String) {
        guard let engine, sessionID != 0, !surroundingLeft.isEmpty else { return }
        surroundingLeft.withCString { ptr in
            chime_sync_context(engine, sessionID, ptr)
        }
    }

    public func processKey(
        asciiChar: UInt8,
        keyCode: UInt16 = 0,
        shift: Bool = false,
        secureInput: Bool = false,
        touchNeighbors: [ChimeTouchNeighbor] = []
    ) -> ChimeEngineResponse {
        guard let engine, sessionID != 0 else { return .empty }
        if touchNeighbors.isEmpty {
            return decodeResponse(
                chime_process_key(engine, sessionID, asciiChar, keyCode, shift, false, secureInput)
            )
        }
        guard let jsonData = try? encoder.encode(touchNeighbors),
              let jsonStr = String(data: jsonData, encoding: .utf8)
        else {
            return decodeResponse(
                chime_process_key(engine, sessionID, asciiChar, keyCode, shift, false, secureInput)
            )
        }
        return jsonStr.withCString { ptr in
            decodeResponse(
                chime_engine_key_with_neighbors_json(
                    engine,
                    sessionID,
                    asciiChar,
                    keyCode,
                    shift,
                    false,
                    secureInput,
                    ptr
                )
            )
        }
    }

    public func validNextPinyinKeyMask() -> UInt32 {
        guard let engine, sessionID != 0 else { return 0 }
        return chime_engine_valid_next_pinyin_keys(engine, sessionID)
    }

    public func selectCandidate(at index: Int) -> ChimeEngineResponse {
        guard let engine, sessionID != 0, index >= 0 else { return .empty }
        return decodeResponse(chime_select_candidate(engine, sessionID, index))
    }

    /// Selects a candidate directly by its 0-based global index across all ranked candidates
    /// (independent of desktop page offsets, for native iOS continuous scrolling).
    public func selectCandidateGlobal(at globalIndex: Int) -> ChimeEngineResponse {
        guard let engine, sessionID != 0, globalIndex >= 0 else { return .empty }
        return decodeResponse(chime_select_candidate_global(engine, sessionID, globalIndex))
    }

    /// Demotes or removes a learned candidate at `globalIndex` (long-press delete/demote on mobile).
    public func demoteCandidateGlobal(at globalIndex: Int) -> ChimeEngineResponse {
        guard let engine, sessionID != 0, globalIndex >= 0 else { return .empty }
        return decodeResponse(chime_demote_candidate_global(engine, sessionID, globalIndex))
    }

    /// Replaces the session's raw composing buffer (e.g., inserting `'` syllable splits or truncating
    /// back to an earlier syllable) and returns the freshly decoded candidates.
    public func editPreeditRaw(_ raw: String) -> ChimeEngineResponse {
        guard let engine, sessionID != 0 else { return .empty }
        return raw.withCString { ptr in
            decodeResponse(chime_edit_preedit_raw(engine, sessionID, ptr))
        }
    }

    /// Lazily fetches `offset..<offset+limit` from the active session's ranked candidates without
    /// mutating engine pagination state.
    public func candidatesSlice(offset: Int, limit: Int) -> ChimeCandidateSlice {
        guard let engine, sessionID != 0, offset >= 0, limit > 0 else { return .empty }
        guard let rawPtr = chime_candidates_slice(engine, sessionID, offset, limit) else {
            return .empty
        }
        defer { chime_string_free(rawPtr) }
        guard let data = String(cString: rawPtr).data(using: .utf8),
              let parsed = try? decoder.decode(ChimeCandidateSlice.self, from: data)
        else {
            return .empty
        }
        return parsed
    }

    public func toggleEnglishMode() -> ChimeEngineResponse {
        guard let engine, sessionID != 0 else { return .empty }
        return decodeResponse(chime_toggle_english(engine, sessionID))
    }

    public func toggleGridExpanded() -> ChimeEngineResponse {
        guard let engine, sessionID != 0 else { return .empty }
        return decodeResponse(chime_toggle_grid(engine, sessionID))
    }

    public func togglePunctuation() -> ChimeEngineResponse {
        guard let engine, sessionID != 0 else { return .empty }
        return decodeResponse(chime_toggle_punctuation(engine, sessionID))
    }

    public func nextCandidatePage() -> ChimeEngineResponse {
        // macOS PageDown virtual keyCode `0x79` advances candidate page cleanly.
        processKey(asciiChar: 0, keyCode: 0x79)
    }

    public func resetSession() {
        guard let engine, sessionID != 0 else { return }
        chime_reset_session(engine, sessionID)
    }

    public func commitCompositionIfActive() -> ChimeEngineResponse {
        guard let engine, sessionID != 0 else { return .empty }
        return decodeResponse(chime_commit_composition(engine, sessionID))
    }

    /// Synchronously re-decodes the active composing session using an external batch neural scorer
    /// (such as `CoreMLMicroReranker` on Apple Neural Engine) to enable mid-sentence open-prefix
    /// beam guidance and `{的, 地, 得}` grammatical polish (`RES-150 Wave 11c`).
    public func rescoreGuided(
        generationID: UInt64,
        scorer: (String, [String]) -> [Float]?
    ) -> ChimeEngineResponse? {
        guard let engine, sessionID != 0 else { return nil }
        final class ScorerBox {
            let scorer: (String, [String]) -> [Float]?
            init(_ scorer: @escaping (String, [String]) -> [Float]?) {
                self.scorer = scorer
            }
        }
        return withoutActuallyEscaping(scorer) { escapingScorer in
            let box = ScorerBox(escapingScorer)
            return withExtendedLifetime(box) {
                let ctx = Unmanaged.passUnretained(box).toOpaque()
                let rawPtr = chime_session_rescore_guided(engine, sessionID, generationID, ctx) {
                    rawCtx, leftPtr, candsPtr, count, outScores in
                    guard let rawCtx, let outScores, count > 0 else { return false }
                    let holder = Unmanaged<ScorerBox>.fromOpaque(rawCtx).takeUnretainedValue()
                    let left = leftPtr.map { String(cString: $0) } ?? ""
                    var texts: [String] = []
                    texts.reserveCapacity(count)
                    if let candsPtr {
                        for i in 0..<count {
                            if let ptr = candsPtr[i] {
                                texts.append(String(cString: ptr))
                            } else {
                                texts.append("")
                            }
                        }
                    }
                    guard let scores = holder.scorer(left, texts), scores.count == count else {
                        return false
                    }
                    for i in 0..<count {
                        outScores[i] = scores[i]
                    }
                    return true
                }
                guard let rawPtr else { return nil }
                return decodeResponse(rawPtr)
            }
        }
    }

    /// Invoked from `UIInputViewController.didReceiveMemoryWarning()` to trim caches & SQLite WAL.
    public func handleMemoryWarning() {
        guard let engine else { return }
        chime_engine_memory_warning(engine)
    }

    public func recordVoiceCommit(_ text: String) {
        guard let engine, sessionID != 0, !text.isEmpty else { return }
        text.withCString { ptr in
            chime_voice_record_commit(engine, sessionID, ptr)
        }
    }

    public func voiceBiasPrompt(surroundingText: String = "") -> String {
        guard let engine, sessionID != 0 else { return "" }
        return surroundingText.withCString { ptr in
            guard let outPtr = chime_voice_bias_prompt(engine, sessionID, ptr) else { return "" }
            defer { chime_string_free(outPtr) }
            return String(cString: outPtr)
        }
    }

    /// Extracts up to `limit` clean, high-information personal entities from Rust `voiceBiasPrompt`
    /// (`memory:` + live terms) for `SFSpeechAudioBufferRecognitionRequest.contextualStrings`.
    public func personalVoiceHotwords(limit: Int = 96) -> [String] {
        guard limit > 0 else { return [] }
        let raw = voiceBiasPrompt(surroundingText: "")
        guard !raw.isEmpty else { return [] }

        var terms: [String] = []
        var seen = Set<String>()
        for line in raw.split(separator: "\n", omittingEmptySubsequences: true) {
            let trimmedLine = line.trimmingCharacters(in: .whitespaces)
            if trimmedLine.hasPrefix("debug_dir:") || trimmedLine.hasPrefix("pack_dicts:") {
                continue
            }
            let payload: String
            if trimmedLine.hasPrefix("memory:") {
                payload = String(trimmedLine.dropFirst("memory:".count))
            } else {
                payload = trimmedLine
            }
            for item in payload.split(separator: ",") {
                let term = item.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !term.isEmpty else { continue }
                let key = term.lowercased()
                if seen.insert(key).inserted {
                    terms.append(term)
                    if terms.count >= limit {
                        return terms
                    }
                }
            }
        }
        return terms
    }

    /// Refreshes the App-Group cached hotword list used by `AppleOnDeviceSpeechEngine`.
    @discardableResult
    public func refreshSharedVoiceHotwords(limit: Int = 96) -> [String] {
        let terms = personalVoiceHotwords(limit: limit)
        VoiceHotwordsStore.save(terms)
        return terms
    }

    public func clearUserHabits() {
        guard let engine else { return }
        chime_clear_user_habits(engine)
        ChimeDarwinNotifier.post(ChimeAppGroup.habitsSyncedNotificationName)
    }

    public func exportUserSyncData() -> Data? {
        guard let engine, let ptr = chime_export_user_sync_json(engine) else { return nil }
        defer { chime_string_free(ptr) }
        return String(cString: ptr).data(using: .utf8)
    }

    public func importUserSyncData(_ data: Data) -> ChimeUserSyncImportReport? {
        guard let engine, let jsonStr = String(data: data, encoding: .utf8) else { return nil }
        let rawPtr: UnsafeMutablePointer<CChar>? = jsonStr.withCString { ptr in
            chime_import_user_sync_json(engine, ptr)
        }
        guard let rawPtr else { return nil }
        defer { chime_string_free(rawPtr) }
        guard let respData = String(cString: rawPtr).data(using: .utf8),
              let report = try? decoder.decode(ChimeUserSyncImportReport.self, from: respData)
        else {
            return nil
        }
        ChimeDarwinNotifier.post(ChimeAppGroup.habitsSyncedNotificationName)
        return report
    }

    @discardableResult
    public func reloadUserHabits() -> Bool {
        guard let engine else { return false }
        return chime_reload_user_habits(engine)
    }

    public func status() -> ChimeEngineStatus? {
        guard let engine, let ptr = chime_get_status_json(engine) else { return nil }
        defer { chime_string_free(ptr) }
        guard let data = String(cString: ptr).data(using: .utf8) else { return nil }
        return try? decoder.decode(ChimeEngineStatus.self, from: data)
    }

    private func decodeResponse(_ rawPtr: UnsafeMutablePointer<CChar>?) -> ChimeEngineResponse {
        guard let rawPtr else { return .empty }
        defer { chime_string_free(rawPtr) }
        guard let data = String(cString: rawPtr).data(using: .utf8),
              let parsed = try? decoder.decode(ChimeEngineResponse.self, from: data)
        else {
            return .empty
        }
        return parsed
    }
}
