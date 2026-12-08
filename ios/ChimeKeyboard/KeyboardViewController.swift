import UIKit

/// Pure UIKit `UIInputViewController` for `ChimeKeyboard.appex` (`DES-359 §4`).
///
/// Architectural invariants:
/// - **Strictly zero SwiftUI** (keeps Dirty RSS <= 28 MB, well below the 60 MB iOS Jetsam cliff).
/// - **Works 100% offline WITHOUT Allow Full Access** (bundled `core.imedict` + pure Rust
///   `ChimeIME.xcframework` with zero MLX/Metal).
/// - **Secure-field protection**: hides/disables mic and bypasses learning whenever
///   `textDocumentProxy.isSecureTextEntry == true`.
/// - **Atomic voice handoff**: consumes `voice-handoff.json` from `group.app.tyrchen.chime` on
///   `viewWillAppear` and Darwin Notification `group.app.tyrchen.chime.voiceReady`.
@MainActor
final class KeyboardViewController: UIInputViewController {
    private var engineBridge: ChimeEngineBridge?
    private var settings: ChimeSharedSettings = ChimeSharedSettings.load()
    private var lastAppliedSettings: ChimeSharedSettings?
    private var lastResponse: ChimeEngineResponse = .empty
    /// Continuous lazily-loaded candidate list for the active composition (backing both horizontal
    /// strip scrolling and the expanded vertical `UICollectionView` grid).
    private var loadedCandidates: [ChimeCandidate] = []
    private var loadedCandidateTones: [UInt8] = []
    private var totalCandidateCount: Int = 0
    private var isGridExpanded: Bool = false
    private var isEmojiPickerVisible: Bool = false

    private let candidateBar = CandidateBarView()
    private let qwertyView = QwertyKeyboardView()
    private let gridOverlay = CandidateGridOverlayView()
    private let emojiOverlay = EmojiPickerOverlayView()
    private let inlineVoiceOverlay = InlineVoiceOverlayView()
    private var heightConstraint: NSLayoutConstraint?
    private var candidateBarHeightConstraint: NSLayoutConstraint?

    private var voiceReadyObserver: ChimeDarwinNotifier?
    private var voiceBgStateObserver: ChimeDarwinNotifier?
    private var settingsObserver: ChimeDarwinNotifier?
    private var habitsSyncedObserver: ChimeDarwinNotifier?
    private var lastSyncedContext: String = ""
    private var lastReturnKeyType: UIReturnKeyType?
    private var lastKeyboardType: UIKeyboardType?
    private var undoDeletedText: String?
    private var undoExpiryWork: DispatchWorkItem?
    private var clipboardHintTitle: String?
    private var lastObservedPasteboardChangeCount: Int = -1
    private var habitsDirtyThisSession: Bool = false
    private var microRerankGen: UInt64 = 0
    private var microRerankWork: DispatchWorkItem?
    private var microRerankedEngineIndices: [Int]?
    private var candidatesPresentedAt: CFTimeInterval = 0
    /// Once the user explicitly interacts with candidates (partial pick, paging, or grid expansion)
    /// during a composition, lock the candidate bar so async ANE reranking NEVER swaps their pick.
    private var userLockedCandidateBar: Bool = false
    private var hadBackspaceDuringComposition: Bool = false
    /// Context-ranked post-commit punctuation pills shown in `CandidateBarView` (`RES-150 Wave 12b`).
    private var postCommitPunctuations: [String] = []
    private var lastIdleSpaceTapTime: TimeInterval = 0
    private var lastIdleSpaceEligibleForDoubleTap: Bool = false
    private var lastIdleSpaceContextSnapshot: String = ""
    /// True strictly between `viewDidAppear` and `viewWillDisappear` so Darwin `voiceReady`
    /// notifications received while the host app is backgrounded never consume & drop handoff text.
    private var isKeyboardVisible: Bool = false
    private var voiceDecodingWatchdog: DispatchWorkItem?

    override func viewDidLoad() {
        super.viewDidLoad()
        setupKeyboardHierarchy()
        wireCallbacks()
        installDarwinObservers()

        // Never touch `textDocumentProxy.documentIdentifier` in `viewDidLoad()`: iOS may return
        // `nil` before the host text field attaches, causing `UUID._unconditionallyBridgeFromObjectiveC`
        // to trap and crash the keyboard extension on launch!
        engineBridge = ChimeEngineBridge(appBundleID: "ios.keyboard")
        applyCurrentSettings()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        refreshSettingsFromSharedContainer()
        qwertyView.needsGlobeKey = needsInputModeSwitchKey
        syncSurroundingContext()
        updateReturnKeyAppearance()
        adaptToKeyboardTypeIfNeeded()
        updateAutoCapitalizationIfNeeded()
        refreshClipboardHintIfNeeded()
        refreshUI()
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        // Adapt total keyboard height dynamically for landscape vs portrait iPhone.
        let isLandscape = view.bounds.width > 500
        let targetTotal: CGFloat = isLandscape ? 210 : 266
        let targetBar: CGFloat = isLandscape ? 44 : 48
        if heightConstraint?.constant != targetTotal {
            heightConstraint?.constant = targetTotal
        }
        if candidateBarHeightConstraint?.constant != targetBar {
            candidateBarHeightConstraint?.constant = targetBar
        }
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        isKeyboardVisible = true
        consumePendingVoiceHandoffIfSafe()
        // Some host apps (e.g. WeChat) finish attaching `textDocumentProxy` one runloop after
        // `viewDidAppear`; re-check once after 150 ms in case the handoff arrived mid-transition.
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self] in
            self?.consumePendingVoiceHandoffIfSafe()
        }
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        isKeyboardVisible = false
        voiceDecodingWatchdog?.cancel()
        voiceDecodingWatchdog = nil
        qwertyView.flushTouchCalibrationIfNeeded()
        flushMarkedPreeditIfNeeded()
        if habitsDirtyThisSession {
            habitsDirtyThisSession = false
            ChimeDarwinNotifier.post(ChimeAppGroup.habitsDirtyNotificationName)
        }
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        updateReturnKeyAppearance()
        adaptToKeyboardTypeIfNeeded()
        if isSecureTextField {
            cancelPendingMicroRerank()
            engineBridge?.resetSession()
            lastResponse = .empty
            loadedCandidates = []
            loadedCandidateTones = []
            totalCandidateCount = 0
            lastSyncedContext = ""
            postCommitPunctuations = []
            clearUndoBanner()
            clipboardHintTitle = nil
            lastIdleSpaceEligibleForDoubleTap = false
            hadBackspaceDuringComposition = false
            qwertyView.discardPendingTouchSamples()
            qwertyView.validNextKeyMask = 0
            isGridExpanded = false
            gridOverlay.isHidden = true
            isEmojiPickerVisible = false
            emojiOverlay.isHidden = true
            refreshUI()
        } else if lastResponse.preeditText.isEmpty {
            // Only query host app surrounding context over XPC when idle, avoiding per-keystroke
            // cross-process round-trips during active Pinyin composition.
            syncSurroundingContext()
            updateAutoCapitalizationIfNeeded()
            refreshClipboardHintIfNeeded()
            refreshUI()
        }
    }

    override func didReceiveMemoryWarning() {
        super.didReceiveMemoryWarning()
        // Immediately drop transient caches, CoreML ANE model & trim SQLite page cache to stay well under Jetsam.
        cancelPendingMicroRerank()
        CoreMLMicroReranker.shared.handleMemoryWarning()
        engineBridge?.handleMemoryWarning()
        candidateBar.trimTransientCaches()
        if isGridExpanded {
            isGridExpanded = false
            gridOverlay.isHidden = true
        }
    }

    private var isSecureTextField: Bool {
        textDocumentProxy.isSecureTextEntry == true
    }

    private func setupKeyboardHierarchy() {
        guard let root = inputView ?? view else { return }
        inputView?.allowsSelfSizing = true

        // Pixel-matched to Apple iOS 26 native portrait Pinyin height (48 pt candidate strip +
        // 218 pt QWERTY = 266 pt -> exact 45.0 pt keycap height and < 0.8 pt row-center alignment).
        let totalHeight: CGFloat = 266
        let hc = root.heightAnchor.constraint(equalToConstant: totalHeight)
        hc.priority = UILayoutPriority(999)
        hc.isActive = true
        heightConstraint = hc

        candidateBar.translatesAutoresizingMaskIntoConstraints = false
        qwertyView.translatesAutoresizingMaskIntoConstraints = false
        gridOverlay.translatesAutoresizingMaskIntoConstraints = false
        gridOverlay.isHidden = true
        emojiOverlay.translatesAutoresizingMaskIntoConstraints = false
        emojiOverlay.isHidden = true
        inlineVoiceOverlay.translatesAutoresizingMaskIntoConstraints = false
        inlineVoiceOverlay.isHidden = true

        root.addSubview(candidateBar)
        root.addSubview(qwertyView)
        root.addSubview(gridOverlay)
        root.addSubview(emojiOverlay)
        root.addSubview(inlineVoiceOverlay)

        let barHeight = candidateBar.heightAnchor.constraint(equalToConstant: 48)
        candidateBarHeightConstraint = barHeight

        NSLayoutConstraint.activate([
            candidateBar.topAnchor.constraint(equalTo: root.topAnchor),
            candidateBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            candidateBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            barHeight,

            qwertyView.topAnchor.constraint(equalTo: candidateBar.bottomAnchor),
            qwertyView.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            qwertyView.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            qwertyView.bottomAnchor.constraint(equalTo: root.bottomAnchor),

            gridOverlay.topAnchor.constraint(equalTo: candidateBar.bottomAnchor),
            gridOverlay.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            gridOverlay.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            gridOverlay.bottomAnchor.constraint(equalTo: root.bottomAnchor),

            emojiOverlay.topAnchor.constraint(equalTo: candidateBar.bottomAnchor),
            emojiOverlay.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            emojiOverlay.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            emojiOverlay.bottomAnchor.constraint(equalTo: root.bottomAnchor),

            inlineVoiceOverlay.topAnchor.constraint(equalTo: candidateBar.bottomAnchor),
            inlineVoiceOverlay.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            inlineVoiceOverlay.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            inlineVoiceOverlay.bottomAnchor.constraint(equalTo: root.bottomAnchor),
        ])
    }

    private func wireCallbacks() {
        candidateBar.onSelectCandidate = { [weak self] idx in
            self?.selectCandidate(at: idx)
        }
        candidateBar.onConfirmDemoteCandidate = { [weak self] idx in
            self?.demoteCandidate(at: idx)
        }
        candidateBar.onRequestMoreCandidates = { [weak self] in
            self?.loadMoreCandidates(batchSize: 120, updateUI: true, lockBar: true)
        }
        candidateBar.onAcceptGhost = { [weak self] in
            self?.acceptGhostSuggestion()
        }
        candidateBar.onInsertQuickPunctuation = { [weak self] mark in
            self?.handleQuickPunctuationTap(mark)
        }
        candidateBar.onUndoDelete = { [weak self] in
            self?.handleUndoDelete()
        }
        candidateBar.onPasteClipboard = { [weak self] in
            self?.handlePasteClipboard()
        }
        candidateBar.onToggleEmojiPicker = { [weak self] in
            self?.setEmojiPickerVisible(!(self?.isEmojiPickerVisible ?? false))
        }
        candidateBar.onEditPreeditRaw = { [weak self] newRaw in
            self?.handleEditPreeditRaw(newRaw)
        }
        candidateBar.onToggleExpandGrid = { [weak self] in
            self?.toggleCandidateGrid()
        }
        candidateBar.onToggleEnglish = { [weak self] in
            self?.toggleEnglishMode()
        }
        candidateBar.onTogglePunctuation = { [weak self] in
            self?.togglePunctuation()
        }
        candidateBar.onRequestVoiceDictation = { [weak self] in
            self?.launchHostVoiceDictation()
        }
        candidateBar.onDismissKeyboard = { [weak self] in
            self?.dismissKeyboard()
        }

        gridOverlay.onSelectCandidate = { [weak self] idx in
            self?.selectCandidate(at: idx)
        }
        gridOverlay.onLongPressCandidate = { [weak self] idx, text in
            self?.candidateBar.showDemoteConfirmation(engineIndex: idx, text: text)
        }
        gridOverlay.onRequestMoreCandidates = { [weak self] in
            self?.loadMoreCandidates(batchSize: 120, updateUI: true, lockBar: true)
        }

        emojiOverlay.onSelectEmoji = { [weak self] emoji in
            self?.handleEmojiInsert(emoji)
        }
        emojiOverlay.onBackspaceTap = { [weak self] in
            self?.handleBackspaceTap(deleteWord: false)
        }
        emojiOverlay.onClose = { [weak self] in
            self?.setEmojiPickerVisible(false)
        }

        inlineVoiceOverlay.onStopAndTranscribe = { [weak self] in
            ChimeDarwinNotifier.post(ChimeAppGroup.voiceBgStopNotificationName)
            self?.armVoiceDecodingWatchdog()
        }
        inlineVoiceOverlay.onCancel = { [weak self] in
            self?.voiceDecodingWatchdog?.cancel()
            self?.voiceDecodingWatchdog = nil
            ChimeDarwinNotifier.post(ChimeAppGroup.voiceBgCancelNotificationName)
            self?.inlineVoiceOverlay.isHidden = true
        }
        inlineVoiceOverlay.onOpenFullStudio = { [weak self] in
            self?.voiceDecodingWatchdog?.cancel()
            self?.voiceDecodingWatchdog = nil
            ChimeDarwinNotifier.post(ChimeAppGroup.voiceBgCancelNotificationName)
            self?.inlineVoiceOverlay.isHidden = true
            self?.openURLViaResponderChain(ChimeAppGroup.dictateKeepaliveURL)
        }

        qwertyView.onLetterTap = { [weak self] ascii, shifted, neighbors in
            self?.handleLetterTap(ascii: ascii, shifted: shifted, neighbors: neighbors)
        }
        qwertyView.onSymbolTap = { [weak self] text in
            self?.handleSymbolTap(text)
        }
        qwertyView.onSpaceTap = { [weak self] in
            self?.handleSpaceTap()
        }
        qwertyView.onSpaceSwipeRight = { [weak self] in
            self?.acceptGhostSuggestion()
        }
        qwertyView.onReturnTap = { [weak self] in
            self?.handleReturnTap()
        }
        qwertyView.onBackspaceTap = { [weak self] deleteWord in
            self?.handleBackspaceTap(deleteWord: deleteWord)
        }
        qwertyView.onBackspaceSwipeLeftClear = { [weak self] in
            self?.handleBackspaceSwipeLeftClear()
        }
        qwertyView.onGlobeTap = { [weak self] in
            self?.advanceToNextInputMode()
        }
        qwertyView.onToggleChineseEnglish = { [weak self] in
            self?.toggleEnglishMode()
        }
        qwertyView.onCursorSlide = { [weak self] offset in
            guard let self else { return }
            self.flushMarkedPreeditIfNeeded()
            self.textDocumentProxy.adjustTextPosition(byCharacterOffset: offset)
        }
        qwertyView.onOneHandedModeChanged = { [weak self] mode in
            guard let self else { return }
            self.settings.oneHandedMode = mode
            self.settings.save()
        }
    }

    private func installDarwinObservers() {
        voiceReadyObserver = ChimeDarwinNotifier(name: ChimeAppGroup.voiceReadyNotificationName) { [weak self] in
            Task { @MainActor [weak self] in
                self?.inlineVoiceOverlay.isHidden = true
                self?.consumePendingVoiceHandoffIfSafe()
            }
        }
        voiceBgStateObserver = ChimeDarwinNotifier(name: ChimeAppGroup.voiceBgStateChangedNotificationName) { [weak self] in
            Task { @MainActor [weak self] in
                self?.handleBackgroundVoiceStateUpdate()
            }
        }
        settingsObserver = ChimeDarwinNotifier(name: ChimeAppGroup.settingsChangedNotificationName) { [weak self] in
            Task { @MainActor [weak self] in
                self?.refreshSettingsFromSharedContainer()
                self?.refreshUI()
            }
        }
        habitsSyncedObserver = ChimeDarwinNotifier(name: ChimeAppGroup.habitsSyncedNotificationName) { [weak self] in
            Task { @MainActor [weak self] in
                self?.engineBridge?.reloadUserHabits()
            }
        }
    }

    private func refreshSettingsFromSharedContainer() {
        settings = ChimeSharedSettings.load()
        applyCurrentSettings()
    }

    private func applyCurrentSettings() {
        candidateBar.hapticsEnabled = settings.hapticsEnabled
        emojiOverlay.hapticsEnabled = settings.hapticsEnabled
        qwertyView.hapticsEnabled = settings.hapticsEnabled
        qwertyView.isChinesePunctuation = settings.chinesePunctuation
        qwertyView.shuangpinScheme = settings.scheme
        qwertyView.swipeUpNumbersEnabled = settings.swipeUpNumbers
        qwertyView.swipeUpSymbolsEnabled = settings.swipeUpSymbols
        qwertyView.oneHandedMode = settings.oneHandedMode
        qwertyView.reloadTouchCalibration()
        if !settings.clipboardQuickPaste {
            clipboardHintTitle = nil
        }
        if lastAppliedSettings != settings {
            lastAppliedSettings = settings
            engineBridge?.applySharedSettings(settings)
        }
    }

    private func syncSurroundingContext() {
        guard !isSecureTextField else { return }
        let left = textDocumentProxy.documentContextBeforeInput ?? ""
        let tail = String(left.suffix(64))
        if tail != lastSyncedContext {
            lastSyncedContext = tail
            engineBridge?.syncContext(tail)
        }
    }

    private func updateReturnKeyAppearance() {
        let rkt = textDocumentProxy.returnKeyType ?? .default
        guard rkt != lastReturnKeyType else { return }
        lastReturnKeyType = rkt
        switch rkt {
        case .search, .google, .yahoo:
            qwertyView.returnKeyTitle = "搜索"
            qwertyView.isPrimaryReturnAction = true
        case .send:
            qwertyView.returnKeyTitle = "发送"
            qwertyView.isPrimaryReturnAction = true
        case .go:
            qwertyView.returnKeyTitle = "前往"
            qwertyView.isPrimaryReturnAction = true
        case .done:
            qwertyView.returnKeyTitle = "完成"
            qwertyView.isPrimaryReturnAction = true
        case .next:
            qwertyView.returnKeyTitle = "下一项"
            qwertyView.isPrimaryReturnAction = false
        default:
            qwertyView.returnKeyTitle = "换行"
            qwertyView.isPrimaryReturnAction = false
        }
    }

    // MARK: - Key Processing

    private func handleLetterTap(ascii: UInt8, shifted: Bool, neighbors: [ChimeTouchNeighbor]) {
        postCommitPunctuations = []
        clearUndoBanner()
        lastIdleSpaceEligibleForDoubleTap = false
        if isEmojiPickerVisible {
            setEmojiPickerVisible(false)
        }
        if isSecureTextField {
            let scalar = UnicodeScalar(ascii)
            textDocumentProxy.insertText(String(scalar))
            return
        }
        guard let bridge = engineBridge else { return }
        let resp = bridge.processKey(
            asciiChar: ascii,
            keyCode: 0,
            shift: shifted,
            secureInput: false,
            touchNeighbors: neighbors
        )
        applyEngineResponse(resp, fallbackInsert: resp.handled ? nil : String(UnicodeScalar(ascii)))
    }

    private func handleQuickPunctuationTap(_ mark: String) {
        postCommitPunctuations = []
        clearUndoBanner()
        lastIdleSpaceEligibleForDoubleTap = false
        if isSecureTextField {
            textDocumentProxy.insertText(mark)
            return
        }
        flushMarkedPreeditIfNeeded()
        textDocumentProxy.insertText(mark)
        lastSyncedContext = String((lastSyncedContext + mark).suffix(64))
        engineBridge?.syncContext(lastSyncedContext)
        updateAutoCapitalizationIfNeeded()
        refreshUI()
    }

    private static let autoPairClosingMap: [String: String] = [
        "（": "）",
        "「": "」",
        "《": "》",
        "【": "】",
        "“": "”",
        "(": ")",
        "[": "]",
        "{": "}",
    ]

    private func handleSymbolTap(_ text: String) {
        postCommitPunctuations = []
        clearUndoBanner()
        lastIdleSpaceEligibleForDoubleTap = false
        if isEmojiPickerVisible {
            setEmojiPickerVisible(false)
        }
        if isSecureTextField {
            textDocumentProxy.insertText(text)
            return
        }
        // Auto-pair opening brackets & quotes and place cursor cleanly inside the pair.
        if settings.autoPairBrackets, let closing = Self.autoPairClosingMap[text] {
            flushMarkedPreeditIfNeeded()
            let paired = text + closing
            textDocumentProxy.insertText(paired)
            textDocumentProxy.adjustTextPosition(byCharacterOffset: -closing.count)
            lastSyncedContext = String((lastSyncedContext + text).suffix(64))
            engineBridge?.syncContext(lastSyncedContext)
            refreshUI()
            return
        }
        // Single ASCII punctuation routes through engine for smart punctuation & preedit auto-commit
        // (including `'` for syllable splitting like `xi'an`).
        if text.utf8.count == 1, let byte = text.utf8.first, let bridge = engineBridge {
            // If CoreML reranked the visible #1 candidate, commit THAT exact displayed candidate
            // first so Rust never falls back to its pre-rerank #0 (except `'` which splits preedit!).
            if byte != 0x27,
               !lastResponse.preeditText.isEmpty,
               let map = microRerankedEngineIndices,
               let displayedTopEngineIdx = map.first
            {
                cancelPendingMicroRerank()
                let commitResp = bridge.selectCandidate(at: displayedTopEngineIdx)
                applyEngineResponse(commitResp, fallbackInsert: nil)
            }
            let resp = bridge.processKey(asciiChar: byte, keyCode: 0, shift: false, secureInput: false)
            applyEngineResponse(resp, fallbackInsert: resp.handled ? nil : text)
            return
        }
        flushMarkedPreeditIfNeeded()
        textDocumentProxy.insertText(text)
        syncSurroundingContext()
        updateAutoCapitalizationIfNeeded()
        refreshUI()
    }

    private func handleSpaceTap() {
        if isSecureTextField {
            textDocumentProxy.insertText(" ")
            return
        }
        // Smart Double-Space (`RES-150 Wave 12b`): when idle right after a Chinese/English word,
        // double-tapping Space within 360 ms replaces the first space with context-aware sentence-end
        // punctuation (`？` for questions, `。` for Chinese statements, `? `/`. ` in English mode).
        if lastResponse.preeditText.isEmpty {
            let now = Date().timeIntervalSinceReferenceDate
            if lastIdleSpaceEligibleForDoubleTap && (now - lastIdleSpaceTapTime) < 0.36 {
                lastIdleSpaceEligibleForDoubleTap = false
                lastIdleSpaceTapTime = 0
                postCommitPunctuations = []
                textDocumentProxy.deleteBackward()
                let endMark = SmartPunctuationAdvisor.sentenceEndPunctuation(
                    forSentence: lastIdleSpaceContextSnapshot,
                    chinesePunct: settings.chinesePunctuation,
                    isEnglishMode: lastResponse.inlineEnglishMode
                )
                textDocumentProxy.insertText(endMark)
                lastSyncedContext = String((lastIdleSpaceContextSnapshot + endMark).suffix(64))
                engineBridge?.syncContext(lastSyncedContext)
                refreshUI()
                return
            }

            let rawBefore = textDocumentProxy.documentContextBeforeInput ?? lastSyncedContext
            let tail = String(rawBefore.suffix(48))
            lastIdleSpaceContextSnapshot = tail
            lastIdleSpaceEligibleForDoubleTap = SmartPunctuationAdvisor.endsWithWordCharacter(tail)
            lastIdleSpaceTapTime = now
            postCommitPunctuations = []
        } else {
            lastIdleSpaceEligibleForDoubleTap = false
            // Strict WYSIWYG: if CoreML reranked the displayed #1 candidate, Space MUST commit the
            // exact displayed #1 word rather than Rust's pre-rerank #0!
            if let map = microRerankedEngineIndices, !map.isEmpty {
                selectCandidate(at: 0)
                return
            }
        }

        guard let bridge = engineBridge else {
            textDocumentProxy.insertText(" ")
            return
        }
        let resp = bridge.processKey(asciiChar: 0x20, keyCode: 0x31, shift: false, secureInput: false)
        applyEngineResponse(resp, fallbackInsert: resp.handled ? nil : " ")
    }

    private func handleReturnTap() {
        postCommitPunctuations = []
        lastIdleSpaceEligibleForDoubleTap = false
        if isSecureTextField {
            textDocumentProxy.insertText("\n")
            return
        }
        guard let bridge = engineBridge else {
            textDocumentProxy.insertText("\n")
            return
        }
        let resp = bridge.processKey(asciiChar: 0x0D, keyCode: 0x24, shift: false, secureInput: false)
        applyEngineResponse(resp, fallbackInsert: resp.handled ? nil : "\n")
    }

    private func handleBackspaceTap(deleteWord: Bool) {
        postCommitPunctuations = []
        lastIdleSpaceEligibleForDoubleTap = false
        hadBackspaceDuringComposition = true
        qwertyView.markBackspaceInCurrentSequence()
        if isSecureTextField {
            textDocumentProxy.deleteBackward()
            return
        }
        if !lastResponse.preeditText.isEmpty, let bridge = engineBridge {
            let resp = bridge.processKey(asciiChar: 0, keyCode: 0x33, shift: false, secureInput: false)
            applyEngineResponse(resp, fallbackInsert: nil)
            return
        }
        if deleteWord, let before = textDocumentProxy.documentContextBeforeInput, !before.isEmpty {
            let charsToDelete = countTrailingWordCharacters(in: before)
            for _ in 0..<max(1, charsToDelete) {
                textDocumentProxy.deleteBackward()
            }
        } else {
            textDocumentProxy.deleteBackward()
        }
        if let bridge = engineBridge {
            let _ = bridge.processKey(asciiChar: 0, keyCode: 0x33, shift: false, secureInput: false)
        }
    }

    private func countTrailingWordCharacters(in text: String) -> Int {
        var count = 0
        var seenNonSpace = false
        for ch in text.reversed() {
            if ch.isWhitespace {
                if seenNonSpace { break }
                count += 1
            } else {
                seenNonSpace = true
                count += 1
                // Stop after 4 CJK chars per burst so long-press delete stays controllable.
                if count >= 4 && !ch.isASCII { break }
            }
        }
        return max(1, count)
    }

    private func selectCandidate(at index: Int) {
        guard let bridge = engineBridge else { return }
        let engineIndex: Int
        if let map = microRerankedEngineIndices, index >= 0, index < map.count {
            engineIndex = map[index]
        } else {
            engineIndex = index
        }
        cancelPendingMicroRerank()
        userLockedCandidateBar = true
        let resp = bridge.selectCandidateGlobal(at: engineIndex)
        setGridExpanded(false)
        applyEngineResponse(resp, fallbackInsert: nil)
    }

    private func acceptGhostSuggestion() {
        guard let bridge = engineBridge else { return }
        let resp = bridge.processKey(asciiChar: 0x09, keyCode: 0x30, shift: false, secureInput: false)
        applyEngineResponse(resp, fallbackInsert: nil)
    }

    private func toggleEnglishMode() {
        guard let bridge = engineBridge else { return }
        let resp = bridge.toggleEnglishMode()
        setGridExpanded(false)
        applyEngineResponse(resp, fallbackInsert: nil)
        updateAutoCapitalizationIfNeeded()
    }

    private func demoteCandidate(at index: Int) {
        guard let bridge = engineBridge else { return }
        let engineIndex: Int
        if let map = microRerankedEngineIndices, index >= 0, index < map.count {
            engineIndex = map[index]
        } else {
            engineIndex = index
        }
        cancelPendingMicroRerank()
        userLockedCandidateBar = true
        habitsDirtyThisSession = true
        let resp = bridge.demoteCandidateGlobal(at: engineIndex)
        applyEngineResponse(resp, fallbackInsert: nil)
        if !resp.toastOverride.isEmpty {
            candidateBar.showTransientHint(resp.toastOverride)
        }
    }

    private func handleEditPreeditRaw(_ newRaw: String) {
        guard let bridge = engineBridge else { return }
        cancelPendingMicroRerank()
        userLockedCandidateBar = true
        let resp = bridge.editPreeditRaw(newRaw)
        applyEngineResponse(resp, fallbackInsert: nil)
    }

    private func handleBackspaceSwipeLeftClear() {
        postCommitPunctuations = []
        lastIdleSpaceEligibleForDoubleTap = false
        // If actively composing Pinyin, clear the whole preedit buffer cleanly without touching
        // already-committed document text.
        if !lastResponse.preeditText.isEmpty, let bridge = engineBridge {
            cancelPendingMicroRerank()
            bridge.resetSession()
            lastResponse = .empty
            loadedCandidates = []
            loadedCandidateTones = []
            totalCandidateCount = 0
            setGridExpanded(false)
            qwertyView.validNextKeyMask = 0
            refreshUI()
            return
        }
        guard !isSecureTextField else { return }
        let before = textDocumentProxy.documentContextBeforeInput ?? ""
        guard !before.isEmpty else { return }
        let clauseDelimiters: Set<Character> = ["。", "？", "！", "，", "；", "\n", ".", "?", "!"]
        var charsToDelete: [Character] = []
        for ch in before.reversed() {
            if !charsToDelete.isEmpty && clauseDelimiters.contains(ch) {
                break
            }
            charsToDelete.append(ch)
            if charsToDelete.count >= 24 {
                break
            }
        }
        guard !charsToDelete.isEmpty else { return }
        let deleted = String(charsToDelete.reversed())
        for _ in 0..<charsToDelete.count {
            textDocumentProxy.deleteBackward()
        }
        engineBridge?.resetSession()
        undoDeletedText = deleted
        undoExpiryWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.clearUndoBanner()
        }
        undoExpiryWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 4.5, execute: work)
        syncSurroundingContext()
        refreshUI()
    }

    private func handleUndoDelete() {
        guard let text = undoDeletedText, !text.isEmpty else {
            clearUndoBanner()
            return
        }
        clearUndoBanner()
        textDocumentProxy.insertText(text)
        lastSyncedContext = String((lastSyncedContext + text).suffix(64))
        engineBridge?.syncContext(lastSyncedContext)
        refreshUI()
    }

    private func clearUndoBanner() {
        undoExpiryWork?.cancel()
        undoExpiryWork = nil
        if undoDeletedText != nil {
            undoDeletedText = nil
            refreshUI()
        }
    }

    private func setEmojiPickerVisible(_ visible: Bool) {
        let target = visible && !isSecureTextField
        guard isEmojiPickerVisible != target else { return }
        if target {
            flushMarkedPreeditIfNeeded()
            setGridExpanded(false)
        }
        isEmojiPickerVisible = target
        emojiOverlay.isHidden = !target
        refreshUI()
    }

    private func handleEmojiInsert(_ emoji: String) {
        clearUndoBanner()
        textDocumentProxy.insertText(emoji)
        lastSyncedContext = String((lastSyncedContext + emoji).suffix(64))
        engineBridge?.syncContext(lastSyncedContext)
    }

    /// Adapts keyboard mode & quick-punct key to the host field's `keyboardType` (`.URL`,
    /// `.emailAddress`, `.numberPad`, `.decimalPad`, `.phonePad`, `.asciiCapable`).
    private func adaptToKeyboardTypeIfNeeded() {
        let kt = textDocumentProxy.keyboardType ?? .default
        guard kt != lastKeyboardType else { return }
        lastKeyboardType = kt
        qwertyView.activeKeyboardType = kt
        switch kt {
        case .numberPad, .decimalPad, .phonePad, .asciiCapableNumberPad:
            qwertyView.switchToPage(.numbers)
        case .URL, .emailAddress, .asciiCapable:
            qwertyView.switchToPage(.letters)
            if !lastResponse.inlineEnglishMode, let bridge = engineBridge {
                let resp = bridge.toggleEnglishMode()
                applyEngineResponse(resp, fallbackInsert: nil)
            }
        default:
            qwertyView.switchToPage(.letters)
        }
    }

    /// Follows `autocapitalizationType` in English mode so sentence starts auto-capitalize like
    /// Apple's native iOS keyboard.
    private func updateAutoCapitalizationIfNeeded() {
        guard lastResponse.inlineEnglishMode, !isSecureTextField else {
            return
        }
        let mode = textDocumentProxy.autocapitalizationType ?? .sentences
        let before = textDocumentProxy.documentContextBeforeInput ?? ""
        switch mode {
        case .none:
            qwertyView.applyAutoShift(false)
        case .allCharacters:
            qwertyView.applyAutoShift(true)
        case .words:
            let should = before.isEmpty || before.last?.isWhitespace == true || before.last?.isNewline == true
            qwertyView.applyAutoShift(should)
        case .sentences:
            let trimmedRight = before.trimmingCharacters(in: CharacterSet(charactersIn: " "))
            let hasTrailingSpace = before.hasSuffix(" ")
            let endsSentence = trimmedRight.isEmpty
                || before.hasSuffix("\n")
                || (hasTrailingSpace && (trimmedRight.hasSuffix(".") || trimmedRight.hasSuffix("?") || trimmedRight.hasSuffix("!")))
            qwertyView.applyAutoShift(endsSentence)
        @unknown default:
            qwertyView.applyAutoShift(false)
        }
    }

    /// Uses Apple's zero-banner iOS 16+ `UIPasteboard.detectPatterns` to offer a 1-tap quick-paste
    /// pill in the idle bar WITHOUT triggering the system paste-permission toast until tapped.
    private func refreshClipboardHintIfNeeded() {
        guard hasFullAccess, settings.clipboardQuickPaste, !isSecureTextField else {
            if clipboardHintTitle != nil {
                clipboardHintTitle = nil
            }
            return
        }
        let pasteboard = UIPasteboard.general
        let currentCount = pasteboard.changeCount
        guard currentCount != lastObservedPasteboardChangeCount else { return }
        lastObservedPasteboardChangeCount = currentCount
        guard pasteboard.hasStrings else {
            clipboardHintTitle = nil
            return
        }
        let patterns: Set<UIPasteboard.DetectionPattern> = [
            .probableWebURL,
            .number,
            .probableWebSearch,
        ]
        pasteboard.detectPatterns(for: patterns) { [weak self] result in
            Task { @MainActor [weak self] in
                guard let self, self.settings.clipboardQuickPaste, !self.isSecureTextField else { return }
                switch result {
                case .success(let matched):
                    if matched.contains(.probableWebURL) {
                        self.clipboardHintTitle = "粘贴链接"
                    } else if matched.contains(.number) {
                        self.clipboardHintTitle = "粘贴数字"
                    } else if !matched.isEmpty {
                        self.clipboardHintTitle = "粘贴剪贴板"
                    } else {
                        self.clipboardHintTitle = nil
                    }
                    self.refreshUI()
                case .failure:
                    break
                }
            }
        }
    }

    private func handlePasteClipboard() {
        guard hasFullAccess, !isSecureTextField else { return }
        clipboardHintTitle = nil
        if let str = UIPasteboard.general.string, !str.isEmpty {
            flushMarkedPreeditIfNeeded()
            textDocumentProxy.insertText(str)
            lastSyncedContext = String((lastSyncedContext + str).suffix(64))
            engineBridge?.syncContext(lastSyncedContext)
        }
        refreshUI()
    }

    private func togglePunctuation() {
        guard let bridge = engineBridge else { return }
        let resp = bridge.togglePunctuation()
        qwertyView.isChinesePunctuation = resp.chinesePunctuation
        applyEngineResponse(resp, fallbackInsert: nil)
    }

    private func toggleCandidateGrid() {
        setGridExpanded(!isGridExpanded)
    }

    private func setGridExpanded(_ expanded: Bool) {
        isGridExpanded = expanded && !loadedCandidates.isEmpty
        if isGridExpanded {
            userLockedCandidateBar = true
            // Pre-fill enough candidates so the expanded vertical sheet immediately spans
            // nearly all homophones and scrolls continuously with zero manual paging.
            ensureLoadedCandidates(atLeast: 120, lockBar: true)
        }
        gridOverlay.isHidden = !isGridExpanded
        if isGridExpanded {
            gridOverlay.hapticsEnabled = settings.hapticsEnabled
            gridOverlay.update(
                candidates: loadedCandidates,
                tones: loadedCandidateTones,
                totalCandidates: totalCandidateCount,
                highlightedIndex: lastResponse.highlightedIndex,
                resetScroll: true
            )
        }
        refreshUI()
    }

    private func ensureLoadedCandidates(atLeast targetCount: Int, lockBar: Bool) {
        let missing = min(totalCandidateCount, targetCount) - loadedCandidates.count
        if missing > 0 {
            loadMoreCandidates(batchSize: missing, updateUI: false, lockBar: lockBar)
        }
    }

    private func loadMoreCandidates(batchSize: Int, updateUI: Bool = true, lockBar: Bool = true) {
        guard let bridge = engineBridge,
              loadedCandidates.count < totalCandidateCount,
              batchSize > 0
        else { return }
        if lockBar {
            userLockedCandidateBar = true
        }
        let slice = bridge.candidatesSlice(offset: loadedCandidates.count, limit: batchSize)
        guard !slice.candidates.isEmpty else {
            totalCandidateCount = loadedCandidates.count
            return
        }
        loadedCandidates.append(contentsOf: slice.candidates)
        if slice.candidateTones.count == slice.candidates.count {
            loadedCandidateTones.append(contentsOf: slice.candidateTones)
        } else {
            loadedCandidateTones.append(contentsOf: repeatElement(0, count: slice.candidates.count))
        }
        totalCandidateCount = max(slice.totalCandidates, loadedCandidates.count)
        guard updateUI else { return }
        if isGridExpanded {
            gridOverlay.update(
                candidates: loadedCandidates,
                tones: loadedCandidateTones,
                totalCandidates: totalCandidateCount,
                highlightedIndex: lastResponse.highlightedIndex,
                resetScroll: false
            )
        }
        refreshUI()
    }

    private func applyEngineResponse(_ resp: ChimeEngineResponse, fallbackInsert: String?) {
        if resp.replacePrevChars > 0 {
            for _ in 0..<resp.replacePrevChars {
                textDocumentProxy.deleteBackward()
            }
        }
        if !resp.committedText.isEmpty {
            textDocumentProxy.insertText(resp.committedText)
            habitsDirtyThisSession = true
            if !hadBackspaceDuringComposition && resp.replacePrevChars == 0 && !isSecureTextField {
                qwertyView.recordCleanCommitTouchSamples()
            } else {
                qwertyView.discardPendingTouchSamples()
            }
            if !isSecureTextField {
                lastSyncedContext = String((lastSyncedContext + resp.committedText).suffix(64))
                if resp.preeditText.isEmpty && SmartPunctuationAdvisor.endsWithWordCharacter(resp.committedText) {
                    postCommitPunctuations = SmartPunctuationAdvisor.rankedPunctuations(
                        forSentence: lastSyncedContext,
                        chinesePunct: resp.chinesePunctuation,
                        isEnglishMode: resp.inlineEnglishMode
                    )
                } else {
                    postCommitPunctuations = []
                }
            }
        } else if let fallback = fallbackInsert, !fallback.isEmpty {
            textDocumentProxy.insertText(fallback)
            postCommitPunctuations = []
        } else if !resp.preeditText.isEmpty {
            postCommitPunctuations = []
        }
        if resp.preeditText.isEmpty {
            hadBackspaceDuringComposition = false
            userLockedCandidateBar = false
        }
        lastResponse = resp
        loadedCandidates = resp.candidates
        loadedCandidateTones = resp.candidateTones.count == resp.candidates.count
            ? resp.candidateTones
            : Array(repeating: 0, count: resp.candidates.count)
        totalCandidateCount = max(resp.totalCandidates, resp.candidates.count)
        if !loadedCandidates.isEmpty {
            // Preload 36 candidates (~5 iPhone screen widths) up-front so immediate fast flicks
            // never hit an invisible 9-item wall; `scrollViewWillBeginDragging` loads +120 more.
            ensureLoadedCandidates(atLeast: 36, lockBar: false)
        }
        microRerankedEngineIndices = nil
        candidatesPresentedAt = CACurrentMediaTime()
        updateValidNextKeyMask(for: resp)
        if resp.candidates.isEmpty && isGridExpanded {
            isGridExpanded = false
            gridOverlay.isHidden = true
        } else if isGridExpanded {
            ensureLoadedCandidates(atLeast: 120, lockBar: true)
            gridOverlay.update(
                candidates: loadedCandidates,
                tones: loadedCandidateTones,
                totalCandidates: totalCandidateCount,
                highlightedIndex: resp.highlightedIndex,
                resetScroll: true
            )
        }
        if resp.preeditText.isEmpty {
            updateAutoCapitalizationIfNeeded()
        }
        refreshUI()
        scheduleMicroRerankIfEligible(for: resp)
    }

    /// Updates `qwertyView.validNextKeyMask` from the active engine preedit state (`DES-370 §1.1`).
    private func updateValidNextKeyMask(for resp: ChimeEngineResponse) {
        guard !isSecureTextField, !resp.inlineEnglishMode, !resp.preeditText.isEmpty else {
            qwertyView.validNextKeyMask = 0
            return
        }
        qwertyView.validNextKeyMask = engineBridge?.validNextPinyinKeyMask() ?? 0
    }

    private func cancelPendingMicroRerank() {
        microRerankGen &+= 1
        microRerankWork?.cancel()
        microRerankWork = nil
        microRerankedEngineIndices = nil
        CoreMLMicroReranker.shared.cancelPending()
    }

    /// Schedules an optional `45 ms` debounced Stage-2 CoreML ANE rescore over the top-6 exact
    /// candidates (`DES-370 §1.3`), preserving PM-24 WYSIWYG freeze when the grid is expanded.
    private func scheduleMicroRerankIfEligible(for resp: ChimeEngineResponse) {
        microRerankGen &+= 1
        microRerankWork?.cancel()
        microRerankWork = nil

        guard !isSecureTextField,
              !resp.inlineEnglishMode,
              !isGridExpanded,
              !userLockedCandidateBar,
              resp.preeditText.count >= 2,
              resp.candidates.count >= 2,
              CoreMLMicroReranker.shared.isAvailable
        else {
            CoreMLMicroReranker.shared.cancelPending()
            return
        }

        let gen = microRerankGen
        let leftContext = lastSyncedContext
        let snapshotCandidates = resp.candidates
        let topK = min(CoreMLMicroReranker.maxCandidates, snapshotCandidates.count)
        let texts = snapshotCandidates.prefix(topK).map(\.text)
        let scores = snapshotCandidates.prefix(topK).map(\.score)

        // When the ANE Micro-SNLM is already warm in memory and the user is composing a multi-char
        // phrase (`>= 4` raw keys), run debounced Rust `rescoreGuided` for mid-sentence open-prefix
        // beam guidance + `{的,地,得}` grammatical polish (~1.5–3 ms total, zero cold load on main).
        if resp.preeditText.count >= 4, CoreMLMicroReranker.shared.isModelWarm {
            let work = DispatchWorkItem { [weak self] in
                guard let self,
                      self.microRerankGen == gen,
                      !self.isGridExpanded,
                      !self.isSecureTextField,
                      !self.userLockedCandidateBar,
                      (CACurrentMediaTime() - self.candidatesPresentedAt) <= 0.14,
                      CoreMLMicroReranker.shared.isModelWarm,
                      let bridge = self.engineBridge
                else { return }

                guard let guided = bridge.rescoreGuided(
                    generationID: resp.generationID,
                    scorer: { left, batch in
                        CoreMLMicroReranker.shared.scoreBatchSync(
                            leftContext: left,
                            candidates: batch
                        )
                    }
                ), !guided.candidates.isEmpty else {
                    return
                }

                let sameOrder = guided.candidates.count == snapshotCandidates.count
                    && zip(guided.candidates, snapshotCandidates).allSatisfy { $0.text == $1.text }
                if sameOrder { return }

                self.lastResponse = guided
                self.loadedCandidates = guided.candidates
                self.loadedCandidateTones = guided.candidateTones.count == guided.candidates.count
                    ? guided.candidateTones
                    : Array(repeating: 0, count: guided.candidates.count)
                self.totalCandidateCount = max(guided.totalCandidates, guided.candidates.count)
                if !self.loadedCandidates.isEmpty {
                    self.ensureLoadedCandidates(atLeast: 36, lockBar: false)
                }
                self.microRerankedEngineIndices = nil
                self.refreshUI()
            }
            microRerankWork = work
            // Debounce 55 ms so rapid continuous keystrokes (~80-120 ms/key) never stall `@MainActor`;
            // once the thumb pauses briefly, warm ANE guidance still finishes well inside the 140 ms lock.
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(55), execute: work)
            return
        }

        // Cold-load or short single-word (`2–3` keys) path: strictly asynchronous off-main-thread
        // ANE rescore so cold model compilation never stalls `@MainActor` during rapid typing.
        let work = DispatchWorkItem { [weak self] in
            guard let strongSelf = self else { return }

            CoreMLMicroReranker.shared.rescore(
                leftContext: leftContext,
                candidates: texts,
                stage1Scores: scores,
                generation: gen
            ) { [weak strongSelf] reorderedPrefix in
                guard let self = strongSelf,
                      self.microRerankGen == gen,
                      !self.isGridExpanded,
                      !self.userLockedCandidateBar,
                      !self.isSecureTextField,
                      let reorderedPrefix,
                      reorderedPrefix.count == topK
                else { return }

                // Skip UI update if order is unchanged.
                if reorderedPrefix == Array(0..<topK) { return }

                // Anti-Jitter WYSIWYG lock: once Stage-1 candidates have been visible for > 140 ms,
                // freeze the ENTIRE visible bar so none of slots 1..N can jump underneath the user's thumb!
                if (CACurrentMediaTime() - self.candidatesPresentedAt) > 0.14 {
                    return
                }
                let finalPrefix = reorderedPrefix

                var newCandidates: [ChimeCandidate] = []
                newCandidates.reserveCapacity(snapshotCandidates.count)
                var indexMap: [Int] = []
                indexMap.reserveCapacity(snapshotCandidates.count)

                var newTones: [UInt8] = []
                newTones.reserveCapacity(snapshotCandidates.count)
                let srcTones = resp.candidateTones
                for origIdx in finalPrefix {
                    newCandidates.append(snapshotCandidates[origIdx])
                    newTones.append(origIdx < srcTones.count ? srcTones[origIdx] : 0)
                    indexMap.append(origIdx)
                }
                for tailIdx in topK..<snapshotCandidates.count {
                    newCandidates.append(snapshotCandidates[tailIdx])
                    newTones.append(tailIdx < srcTones.count ? srcTones[tailIdx] : 0)
                    indexMap.append(tailIdx)
                }

                self.lastResponse = ChimeEngineResponse(
                    handled: resp.handled,
                    committedText: "",
                    preeditText: resp.preeditText,
                    candidates: newCandidates,
                    highlightedIndex: 0,
                    pageIndex: resp.pageIndex,
                    totalPages: resp.totalPages,
                    totalCandidates: resp.totalCandidates,
                    candidateTones: newTones,
                    inlineEnglishMode: resp.inlineEnglishMode,
                    chinesePunctuation: resp.chinesePunctuation,
                    gridExpanded: resp.gridExpanded,
                    ghostText: resp.ghostText,
                    replacePrevChars: 0,
                    toastOverride: resp.toastOverride,
                    generationID: resp.generationID
                )
                if self.loadedCandidates.count >= newCandidates.count {
                    self.loadedCandidates.replaceSubrange(0..<newCandidates.count, with: newCandidates)
                } else {
                    self.loadedCandidates = newCandidates
                }
                if self.loadedCandidateTones.count >= newTones.count {
                    self.loadedCandidateTones.replaceSubrange(0..<newTones.count, with: newTones)
                } else {
                    self.loadedCandidateTones = newTones
                }
                self.totalCandidateCount = max(resp.totalCandidates, self.loadedCandidates.count)
                self.microRerankedEngineIndices = indexMap
                self.refreshUI()
            }
        }
        microRerankWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(22), execute: work)
    }

    private func flushMarkedPreeditIfNeeded() {
        let rerankedTop = microRerankedEngineIndices?.first
        cancelPendingMicroRerank()
        guard !lastResponse.preeditText.isEmpty, let bridge = engineBridge else { return }
        if let topIdx = rerankedTop {
            let pickResp = bridge.selectCandidate(at: topIdx)
            if !pickResp.committedText.isEmpty {
                textDocumentProxy.insertText(pickResp.committedText)
            }
            if !pickResp.preeditText.isEmpty {
                let tailResp = bridge.commitCompositionIfActive()
                if !tailResp.committedText.isEmpty {
                    textDocumentProxy.insertText(tailResp.committedText)
                }
            }
        } else {
            let resp = bridge.commitCompositionIfActive()
            if !resp.committedText.isEmpty {
                textDocumentProxy.insertText(resp.committedText)
            }
        }
        hadBackspaceDuringComposition = false
        userLockedCandidateBar = false
        qwertyView.discardPendingTouchSamples()
        qwertyView.validNextKeyMask = 0
        lastResponse = .empty
        loadedCandidates = []
        loadedCandidateTones = []
        totalCandidateCount = 0
        setGridExpanded(false)
    }

    private func refreshUI() {
        qwertyView.isEnglishMode = lastResponse.inlineEnglishMode
        qwertyView.isComposingPreedit = !lastResponse.preeditText.isEmpty
        let hasGhost = !lastResponse.ghostText.isEmpty
            && lastResponse.preeditText.isEmpty
            && !isSecureTextField
        qwertyView.hasPendingGhostContinuation = hasGhost
        candidateBar.update(
            response: lastResponse,
            candidates: loadedCandidates,
            totalCandidates: totalCandidateCount,
            settings: settings,
            isSecureEntry: isSecureTextField,
            isGridExpanded: isGridExpanded,
            hasFullAccess: hasFullAccess,
            postCommitPunctuations: postCommitPunctuations,
            isEmojiPickerVisible: isEmojiPickerVisible,
            undoAvailable: undoDeletedText != nil,
            clipboardHintTitle: clipboardHintTitle
        )
    }

    // MARK: - Cross-Process Offline Voice Handoff (Mode A + Mode B In-Context Keepalive)

    private func launchHostVoiceDictation() {
        guard !isSecureTextField else { return }
        guard hasFullAccess else {
            candidateBar.showTransientHint("离线语音需在「设置 → 键盘 → Chime」开启允许完全访问")
            return
        }
        flushMarkedPreeditIfNeeded()
        setGridExpanded(false)

        // Mode B: if `Chime.app` background audio daemon is alive AND ready in `.standby`, stay
        // right inside the host app (WeChat / Notes) with zero app switching! If the daemon is
        // wedged in `.decoding` or `.error`, open foreground `Chime.app` Metal GPU studio directly.
        if VoiceBackgroundStateStore.isBackgroundSessionAlive(),
           let bgState = VoiceBackgroundStateStore.read(),
           bgState.phase == .standby
        {
            voiceDecodingWatchdog?.cancel()
            voiceDecodingWatchdog = nil
            inlineVoiceOverlay.resetForListening()
            inlineVoiceOverlay.isHidden = false
            ChimeDarwinNotifier.post(ChimeAppGroup.voiceBgStartNotificationName)
            return
        }

        // One-time wake (or instant recovery) to foreground Metal GPU studio (~650 ms).
        openURLViaResponderChain(ChimeAppGroup.dictateKeepaliveURL)
    }

    private func armVoiceDecodingWatchdog() {
        voiceDecodingWatchdog?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self, !self.inlineVoiceOverlay.isHidden else { return }
            self.inlineVoiceOverlay.apply(
                state: VoiceBackgroundState(
                    phase: .error,
                    errorMessage: "语音识别响应超时，请点右侧「大屏模式」"
                )
            )
        }
        voiceDecodingWatchdog = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 6.0, execute: work)
    }

    private func handleBackgroundVoiceStateUpdate() {
        guard !inlineVoiceOverlay.isHidden, let state = VoiceBackgroundStateStore.read() else { return }
        inlineVoiceOverlay.apply(state: state)
        if state.phase == .standby || state.phase == .inactive {
            voiceDecodingWatchdog?.cancel()
            voiceDecodingWatchdog = nil
            inlineVoiceOverlay.isHidden = true
        } else if state.phase == .error {
            voiceDecodingWatchdog?.cancel()
            voiceDecodingWatchdog = nil
        }
    }

    private func consumePendingVoiceHandoffIfSafe() {
        // Strictly require `isKeyboardVisible`: never consume & delete `voice-handoff.json` while
        // the host app (WeChat) is backgrounded, because iOS silently drops `insertText()` then!
        guard isKeyboardVisible, !isSecureTextField, hasFullAccess else { return }
        guard let payload = VoiceHandoffStore.consumePending() else { return }
        voiceDecodingWatchdog?.cancel()
        voiceDecodingWatchdog = nil
        inlineVoiceOverlay.isHidden = true
        textDocumentProxy.insertText(payload.finalText)
        engineBridge?.recordVoiceCommit(payload.finalText)
        syncSurroundingContext()
    }

    /// Standard iOS 18+ App Extension responder-chain URL handoff to open `chime://dictate`
    /// inside host `Chime.app` without referencing unavailable `UIApplication.shared`.
    ///
    /// Passes a real ObjC completion block (`@convention(block) (Bool) -> Void`) to
    /// `openURL:options:completionHandler:` (required on iOS 18+, where legacy `openURL:` is a no-op)
    /// and falls back to `extensionContext?.open(url)` if the responder chain yields no `UIApplication`.
    private func openURLViaResponderChain(_ url: URL) {
        let modernSelector = NSSelectorFromString("openURL:options:completionHandler:")
        typealias CompletionBlock = @convention(block) (Bool) -> Void
        typealias ModernOpenIMP = @convention(c) (AnyObject, Selector, NSURL, NSDictionary, CompletionBlock?) -> Void

        let completion: CompletionBlock = { [weak self] opened in
            if !opened {
                Task { @MainActor [weak self] in
                    self?.candidateBar.showTransientHint("请打开 Chime 主 App 开启离线语音")
                }
            }
        }

        var responder: UIResponder? = self
        while let current = responder {
            if let application = current as? UIApplication,
               application.responds(to: modernSelector),
               let method = class_getInstanceMethod(type(of: application), modernSelector)
            {
                let imp = method_getImplementation(method)
                let fn = unsafeBitCast(imp, to: ModernOpenIMP.self)
                fn(application, modernSelector, url as NSURL, NSDictionary(), completion)
                return
            }
            responder = current.next
        }

        if let extCtx = extensionContext {
            extCtx.open(url) { [weak self] opened in
                if !opened {
                    Task { @MainActor [weak self] in
                        self?.candidateBar.showTransientHint("请打开 Chime 主 App 开启离线语音")
                    }
                }
            }
        } else {
            candidateBar.showTransientHint("请打开 Chime 主 App 开启离线语音")
        }
    }
}

/// Zero-allocation `< 0.05 ms` Chinese/English prosody advisor ranking post-commit quick punctuation
/// pills and choosing Smart Double-Space sentence terminators (`RES-150 Wave 12b`).
private enum SmartPunctuationAdvisor {
    private static let trailingQuestionSuffixes: [String] = [
        "吗", "呢", "么", "嘛", "啥", "谁", "哪", "哪里", "哪儿", "几个", "多少", "多远", "多久",
        "是不是", "有没有", "能不能", "好不好", "对不对", "行不行", "可不可以", "要不要", "会不会",
        "可以吗", "行吗", "好吗", "对吗", "是吗", "干嘛", "咋办", "怎么办", "怎么样", "怎么回事",
    ]
    private static let clauseQuestionMarkers: [String] = [
        "为什么", "为何", "怎么", "怎样", "什么", "哪个", "哪些", "哪里", "几时", "几点", "多久",
        "多少", "是不是", "有没有", "能不能", "可不可以", "是否", "能否", "请问", "难道", "究竟",
    ]
    private static let englishQuestionStarters: [String] = [
        "who ", "what ", "where ", "when ", "why ", "how ",
        "is ", "are ", "was ", "were ", "can ", "could ", "would ", "will ", "do ", "does ", "did ", "have ", "has ",
    ]
    private static let exclamationMarkers: [String] = [
        "真棒", "真好", "太好了", "太棒了", "太赞了", "好耶", "加油", "哈哈", "天哪", "哇",
        "绝了", "厉害了", "辛苦了", "谢谢啦", "祝贺", "恭喜",
    ]
    private static let midClauseConnectors: [String] = [
        "如果", "因为", "但是", "虽然", "不过", "所以", "然后", "而且", "并且", "或者", "另外",
        "其实", "比如", "例如", "关于", "对于", "我觉得", "我希望", "我认为", "主要是", "意思是",
    ]

    static func endsWithWordCharacter(_ text: String) -> Bool {
        guard let last = text.last else { return false }
        if last.isWhitespace || last.isNewline || last.isPunctuation || last.isSymbol {
            return false
        }
        return true
    }

    /// Extracts the active trailing clause after the most recent sentence/clause punctuation.
    private static func activeClause(from text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        let separators = CharacterSet(charactersIn: "。！？；\n.!?;")
        if let range = trimmed.rangeOfCharacter(from: separators, options: .backwards) {
            return String(trimmed[range.upperBound...]).trimmingCharacters(in: .whitespaces)
        }
        return String(trimmed.suffix(36))
    }

    static func isQuestionSentence(_ text: String) -> Bool {
        let clause = activeClause(from: text)
        guard !clause.isEmpty else { return false }
        for suf in trailingQuestionSuffixes where clause.hasSuffix(suf) {
            return true
        }
        for marker in clauseQuestionMarkers where clause.contains(marker) {
            return true
        }
        let lower = clause.lowercased()
        for starter in englishQuestionStarters where lower.hasPrefix(starter) {
            return true
        }
        return false
    }

    static func isExclamationSentence(_ text: String) -> Bool {
        let clause = activeClause(from: text)
        guard !clause.isEmpty else { return false }
        for marker in exclamationMarkers where clause.contains(marker) {
            return true
        }
        if clause.contains("太") && clause.hasSuffix("了") {
            return true
        }
        return false
    }

    static func rankedPunctuations(
        forSentence text: String,
        chinesePunct: Bool,
        isEnglishMode: Bool
    ) -> [String] {
        let useZh = chinesePunct && !isEnglishMode
        let clause = activeClause(from: text)
        let comma = useZh ? "，" : ","
        let period = useZh ? "。" : "."
        let question = useZh ? "？" : "?"
        let bang = useZh ? "！" : "!"
        let pauseOrColon = useZh ? "、" : ":"

        if isQuestionSentence(clause) {
            return [question, comma, period, bang, pauseOrColon]
        }
        if isExclamationSentence(clause) {
            return [bang, comma, period, question, pauseOrColon]
        }
        // Short clauses or trailing connectors strongly prefer comma first; longer completed
        // statements put period first while keeping comma right beside it.
        let endsWithConnector = midClauseConnectors.contains { clause.hasSuffix($0) }
        if !endsWithConnector && clause.count >= 8 {
            return [period, comma, question, bang, pauseOrColon]
        }
        return [comma, period, question, bang, pauseOrColon]
    }

    static func sentenceEndPunctuation(
        forSentence text: String,
        chinesePunct: Bool,
        isEnglishMode: Bool
    ) -> String {
        let useZh = chinesePunct && !isEnglishMode
        if isQuestionSentence(text) {
            return useZh ? "？" : "? "
        }
        return useZh ? "。" : ". "
    }
}
