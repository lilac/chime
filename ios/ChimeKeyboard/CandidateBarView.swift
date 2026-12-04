import UIKit

/// Pure UIKit candidate strip, inline preedit display, quick mode/mic toolbar, and expandable
/// homophone grid overlay (`DES-359 §4.1` — strictly zero SwiftUI to stay under 28 MB Jetsam).
@MainActor
final class CandidateBarView: UIView {
    var onSelectCandidate: ((Int) -> Void)?
    var onAcceptGhost: (() -> Void)?
    var onInsertQuickPunctuation: ((String) -> Void)?
    var onToggleExpandGrid: (() -> Void)?
    var onToggleEnglish: (() -> Void)?
    var onTogglePunctuation: (() -> Void)?
    var onRequestVoiceDictation: (() -> Void)?
    var onDismissKeyboard: (() -> Void)?

    private let separatorLine = UIView()
    private let preeditLabel = UILabel()
    private let scrollView = UIScrollView()
    private let candidateStack = UIStackView()
    private let rightAccessoryStack = UIStackView()
    private let composingGhostChip = UIButton(type: .system)

    // Post-commit zero-switch smart punctuation + mobile Tab continuation bar (Wave 12b)
    private let postCommitStack = UIStackView()
    private var postCommitPunctButtons: [UIButton] = []
    private let postCommitGhostButton = UIButton(type: .system)
    private let postCommitMicButton = UIButton(type: .system)
    private var currentPostCommitPuncts: [String] = []
    private var lastShowingPostCommit: Bool = false

    // Idle quick toolbar (shown when not composing)
    private let toolbarStack = UIStackView()
    private let modeButton = UIButton(type: .system)
    private let punctButton = UIButton(type: .system)
    private let schemeBadge = UILabel()
    private let ghostButton = UIButton(type: .system)
    private let hintLabel = UILabel()
    private let micButton = UIButton(type: .system)
    private let expandButton = UIButton(type: .system)
    private let dismissButton = UIButton(type: .system)

    private struct IndexedCandidate: Equatable {
        let engineIndex: Int
        let candidate: ChimeCandidate
    }

    private final class CandidatePillButton: UIButton {
        override var intrinsicContentSize: CGSize {
            let base = super.intrinsicContentSize
            return CGSize(width: max(36, base.width + 20), height: max(30, base.height + 4))
        }
    }

    private var candidateButtons: [CandidatePillButton] = []
    private var currentCandidates: [IndexedCandidate] = []
    private var lastHighlightedIndex: Int = -1
    private var isGridExpanded = false
    private var isSecureEntry = false
    private var voiceEnabled = false

    // Cached state & static resources to avoid per-keystroke UIKit allocations/relayout
    private var lastInlineEnglish: Bool?
    private var lastChinesePunct: Bool?
    private var lastSchemeName: String = ""
    private var lastExpandedIconState: Bool?
    private var lastPreeditText: String = ""
    private var lastGhostText: String = ""
    private var lastComposingGhostText: String = ""
    private var lastIsComposing: Bool?
    private let chevronDownImage = UIImage(
        systemName: "chevron.down",
        withConfiguration: UIImage.SymbolConfiguration(pointSize: 15, weight: .semibold)
    )
    private let chevronUpImage = UIImage(
        systemName: "chevron.up",
        withConfiguration: UIImage.SymbolConfiguration(pointSize: 15, weight: .semibold)
    )
    private let regularCandidateFont = UIFont.systemFont(ofSize: 18, weight: .regular)
    private let primaryCandidateFont = UIFont.systemFont(ofSize: 18, weight: .semibold)

    override init(frame: CGRect) {
        super.init(frame: frame)
        setupViews()
        applyTheme()
        registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (self: Self, _) in
            self.applyTheme()
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    private func setupViews() {
        translatesAutoresizingMaskIntoConstraints = false

        separatorLine.translatesAutoresizingMaskIntoConstraints = false
        addSubview(separatorLine)

        preeditLabel.translatesAutoresizingMaskIntoConstraints = false
        preeditLabel.font = .monospacedSystemFont(ofSize: 12, weight: .medium)
        preeditLabel.lineBreakMode = .byTruncatingHead
        preeditLabel.isHidden = true
        addSubview(preeditLabel)

        scrollView.translatesAutoresizingMaskIntoConstraints = false
        scrollView.showsHorizontalScrollIndicator = false
        scrollView.showsVerticalScrollIndicator = false
        scrollView.alwaysBounceHorizontal = true
        scrollView.contentInsetAdjustmentBehavior = .never
        scrollView.clipsToBounds = true
        if #available(iOS 26.0, *) {
            scrollView.topEdgeEffect.isHidden = true
            scrollView.bottomEdgeEffect.isHidden = true
            scrollView.leftEdgeEffect.isHidden = true
            scrollView.rightEdgeEffect.isHidden = true
        }
        scrollView.isHidden = true
        addSubview(scrollView)

        candidateStack.translatesAutoresizingMaskIntoConstraints = false
        candidateStack.axis = .horizontal
        candidateStack.alignment = .fill
        candidateStack.spacing = 4
        scrollView.addSubview(candidateStack)

        toolbarStack.translatesAutoresizingMaskIntoConstraints = false
        toolbarStack.axis = .horizontal
        toolbarStack.alignment = .center
        toolbarStack.spacing = 8
        addSubview(toolbarStack)

        configurePillButton(modeButton, title: "中")
        modeButton.addTarget(self, action: #selector(handleModeTap), for: .touchUpInside)

        configurePillButton(punctButton, title: "。，")
        punctButton.addTarget(self, action: #selector(handlePunctTap), for: .touchUpInside)

        schemeBadge.font = .systemFont(ofSize: 11, weight: .medium)
        schemeBadge.text = "全拼"

        var ghostCfg = UIButton.Configuration.plain()
        ghostCfg.contentInsets = NSDirectionalEdgeInsets(top: 4, leading: 10, bottom: 4, trailing: 10)
        ghostCfg.titleLineBreakMode = .byTruncatingTail
        ghostButton.configuration = ghostCfg
        ghostButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .medium)
        ghostButton.layer.cornerRadius = 10
        ghostButton.isHidden = true
        ghostButton.addTarget(self, action: #selector(handleGhostTap), for: .touchUpInside)

        var composingGhostCfg = UIButton.Configuration.plain()
        composingGhostCfg.contentInsets = NSDirectionalEdgeInsets(top: 4, leading: 8, bottom: 4, trailing: 8)
        composingGhostCfg.titleLineBreakMode = .byTruncatingTail
        composingGhostChip.configuration = composingGhostCfg
        composingGhostChip.titleLabel?.font = .systemFont(ofSize: 13, weight: .medium)
        composingGhostChip.layer.cornerRadius = 9
        composingGhostChip.setContentCompressionResistancePriority(.defaultHigh, for: .horizontal)
        composingGhostChip.isHidden = true
        composingGhostChip.addTarget(self, action: #selector(handleGhostTap), for: .touchUpInside)

        hintLabel.font = .systemFont(ofSize: 12, weight: .regular)
        hintLabel.lineBreakMode = .byTruncatingTail
        hintLabel.isHidden = true

        let spacer = UIView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)

        let micConfig = UIImage.SymbolConfiguration(pointSize: 13.5, weight: .semibold)
        var micCfg = UIButton.Configuration.plain()
        micCfg.image = UIImage(systemName: "waveform", withConfiguration: micConfig)
        micCfg.title = "语音"
        micCfg.imagePadding = 4
        micCfg.contentInsets = NSDirectionalEdgeInsets(top: 5, leading: 10, bottom: 5, trailing: 11)
        micCfg.titleTextAttributesTransformer = UIConfigurationTextAttributesTransformer { incoming in
            var out = incoming
            out.font = .systemFont(ofSize: 13, weight: .semibold)
            return out
        }
        micButton.configuration = micCfg
        micButton.layer.cornerRadius = 14
        micButton.accessibilityLabel = "Chime 离线语音听写"
        micButton.addTarget(self, action: #selector(handleMicTap), for: .touchUpInside)

        // Minimalist native idle strip: no duplicate `[中]` / `[全拼]` / `[。，]` clutter.
        toolbarStack.addArrangedSubview(hintLabel)
        toolbarStack.addArrangedSubview(ghostButton)
        toolbarStack.addArrangedSubview(spacer)
        toolbarStack.addArrangedSubview(micButton)

        // Post-commit smart punctuation + mobile Tab continuation bar (calm, borderless native style).
        postCommitStack.translatesAutoresizingMaskIntoConstraints = false
        postCommitStack.axis = .horizontal
        postCommitStack.alignment = .center
        postCommitStack.spacing = 4
        postCommitStack.isHidden = true
        addSubview(postCommitStack)

        for idx in 0..<5 {
            let btn = UIButton(type: .system)
            btn.tag = idx
            btn.titleLabel?.font = .systemFont(ofSize: 18, weight: idx == 0 ? .semibold : .regular)
            btn.layer.cornerRadius = 8
            btn.widthAnchor.constraint(greaterThanOrEqualToConstant: idx == 0 ? 38 : 32).isActive = true
            btn.heightAnchor.constraint(equalToConstant: 32).isActive = true
            btn.addTarget(self, action: #selector(handleQuickPunctTap(_:)), for: .touchUpInside)
            postCommitPunctButtons.append(btn)
            postCommitStack.addArrangedSubview(btn)
        }

        let postCommitSpacer = UIView()
        postCommitSpacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        postCommitStack.addArrangedSubview(postCommitSpacer)

        var pcGhostCfg = UIButton.Configuration.plain()
        pcGhostCfg.contentInsets = NSDirectionalEdgeInsets(top: 5, leading: 10, bottom: 5, trailing: 10)
        pcGhostCfg.titleLineBreakMode = .byTruncatingTail
        postCommitGhostButton.configuration = pcGhostCfg
        postCommitGhostButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .semibold)
        postCommitGhostButton.layer.cornerRadius = 10
        postCommitGhostButton.isHidden = true
        postCommitGhostButton.addTarget(self, action: #selector(handleGhostTap), for: .touchUpInside)
        postCommitStack.addArrangedSubview(postCommitGhostButton)

        postCommitMicButton.configuration = micCfg
        postCommitMicButton.layer.cornerRadius = 14
        postCommitMicButton.accessibilityLabel = "Chime 离线语音听写"
        postCommitMicButton.addTarget(self, action: #selector(handleMicTap), for: .touchUpInside)
        postCommitStack.addArrangedSubview(postCommitMicButton)

        rightAccessoryStack.translatesAutoresizingMaskIntoConstraints = false
        rightAccessoryStack.axis = .horizontal
        rightAccessoryStack.alignment = .center
        rightAccessoryStack.spacing = 4
        rightAccessoryStack.isHidden = true
        addSubview(rightAccessoryStack)

        expandButton.translatesAutoresizingMaskIntoConstraints = false
        let chevronCfg = UIImage.SymbolConfiguration(pointSize: 15, weight: .semibold)
        expandButton.setImage(
            UIImage(systemName: "chevron.down", withConfiguration: chevronCfg),
            for: .normal
        )
        expandButton.accessibilityLabel = "展开更多候选"
        expandButton.isHidden = true
        expandButton.addTarget(self, action: #selector(handleExpandTap), for: .touchUpInside)

        rightAccessoryStack.addArrangedSubview(composingGhostChip)
        rightAccessoryStack.addArrangedSubview(expandButton)

        NSLayoutConstraint.activate([
            separatorLine.topAnchor.constraint(equalTo: topAnchor),
            separatorLine.leadingAnchor.constraint(equalTo: leadingAnchor),
            separatorLine.trailingAnchor.constraint(equalTo: trailingAnchor),
            separatorLine.heightAnchor.constraint(equalToConstant: 0.5),

            preeditLabel.topAnchor.constraint(equalTo: topAnchor, constant: 2),
            preeditLabel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 10),
            preeditLabel.trailingAnchor.constraint(equalTo: rightAccessoryStack.leadingAnchor, constant: -6),
            preeditLabel.heightAnchor.constraint(equalToConstant: 14),

            scrollView.topAnchor.constraint(equalTo: preeditLabel.bottomAnchor, constant: 0),
            scrollView.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 4),
            scrollView.trailingAnchor.constraint(equalTo: rightAccessoryStack.leadingAnchor, constant: -4),
            scrollView.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -2),

            candidateStack.topAnchor.constraint(equalTo: scrollView.contentLayoutGuide.topAnchor),
            candidateStack.bottomAnchor.constraint(equalTo: scrollView.contentLayoutGuide.bottomAnchor),
            candidateStack.leadingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.leadingAnchor),
            candidateStack.trailingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.trailingAnchor),
            candidateStack.heightAnchor.constraint(equalTo: scrollView.frameLayoutGuide.heightAnchor),

            rightAccessoryStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -4),
            rightAccessoryStack.centerYAnchor.constraint(equalTo: centerYAnchor),
            composingGhostChip.widthAnchor.constraint(lessThanOrEqualToConstant: 148),
            expandButton.widthAnchor.constraint(equalToConstant: 36),
            expandButton.heightAnchor.constraint(equalToConstant: 36),

            toolbarStack.topAnchor.constraint(equalTo: topAnchor, constant: 4),
            toolbarStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),
            toolbarStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 10),
            toolbarStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -10),

            postCommitStack.topAnchor.constraint(equalTo: topAnchor, constant: 4),
            postCommitStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),
            postCommitStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            postCommitStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -8),

            ghostButton.widthAnchor.constraint(lessThanOrEqualToConstant: 196),
            postCommitGhostButton.widthAnchor.constraint(lessThanOrEqualToConstant: 132),
            micButton.heightAnchor.constraint(equalToConstant: 28),
            postCommitMicButton.heightAnchor.constraint(equalToConstant: 28),
        ])
    }

    private func configurePillButton(_ button: UIButton, title: String) {
        var cfg = UIButton.Configuration.plain()
        cfg.contentInsets = NSDirectionalEdgeInsets(top: 4, leading: 9, bottom: 4, trailing: 9)
        cfg.title = title
        button.configuration = cfg
        button.titleLabel?.font = .systemFont(ofSize: 13, weight: .semibold)
        button.layer.cornerRadius = 8
    }

    private static func isCompletionCandidate(_ candidate: ChimeCandidate) -> Bool {
        candidate.kind.caseInsensitiveCompare("Completion") == .orderedSame
    }

    func update(
        response: ChimeEngineResponse,
        settings: ChimeSharedSettings,
        isSecureEntry: Bool,
        isGridExpanded: Bool,
        hasFullAccess: Bool = true,
        postCommitPunctuations: [String] = []
    ) {
        self.isSecureEntry = isSecureEntry
        self.voiceEnabled = settings.voiceEnabled
        self.isGridExpanded = isGridExpanded

        // PM-24 Bar Exactness: ghost/completion suggestions NEVER enter primary candidate cells;
        // filter any `Completion` items out of primary cells and isolate them strictly in the
        // dedicated right-side ghost chip.
        var primaryCandidates: [IndexedCandidate] = []
        primaryCandidates.reserveCapacity(response.candidates.count)
        var completionFallbackGhost = ""
        for (idx, candidate) in response.candidates.enumerated() {
            if Self.isCompletionCandidate(candidate) {
                if completionFallbackGhost.isEmpty {
                    completionFallbackGhost = candidate.text
                }
                continue
            }
            primaryCandidates.append(IndexedCandidate(engineIndex: idx, candidate: candidate))
        }

        let rawGhost = response.ghostText.isEmpty ? completionFallbackGhost : response.ghostText
        let effectiveGhost = (!rawGhost.isEmpty && !isSecureEntry) ? rawGhost : ""

        let isComposing = !response.preeditText.isEmpty || !primaryCandidates.isEmpty
        let showPostCommit = !isComposing && !isSecureEntry && !postCommitPunctuations.isEmpty && hintLabel.isHidden
        if lastIsComposing != isComposing || lastShowingPostCommit != showPostCommit {
            lastIsComposing = isComposing
            lastShowingPostCommit = showPostCommit
            toolbarStack.isHidden = isComposing || showPostCommit
            postCommitStack.isHidden = !showPostCommit
            preeditLabel.isHidden = !isComposing
            scrollView.isHidden = !isComposing
            rightAccessoryStack.isHidden = !isComposing
        }

        let shouldHideExpand = !isComposing || primaryCandidates.count <= 3
        if expandButton.isHidden != shouldHideExpand {
            expandButton.isHidden = shouldHideExpand
        }
        if lastExpandedIconState != isGridExpanded {
            lastExpandedIconState = isGridExpanded
            expandButton.setImage(isGridExpanded ? chevronUpImage : chevronDownImage, for: .normal)
        }

        if !isComposing {
            if !composingGhostChip.isHidden {
                composingGhostChip.isHidden = true
                lastComposingGhostText = ""
            }
            if lastInlineEnglish != response.inlineEnglishMode {
                lastInlineEnglish = response.inlineEnglishMode
                modeButton.setTitle(response.inlineEnglishMode ? "En" : "中", for: .normal)
            }
            if lastChinesePunct != response.chinesePunctuation {
                lastChinesePunct = response.chinesePunctuation
                punctButton.setTitle(response.chinesePunctuation ? "。，" : ".,", for: .normal)
            }
            let schemeName = settings.scheme.displayName
            if lastSchemeName != schemeName {
                lastSchemeName = schemeName
                schemeBadge.text = schemeName
            }
            // Always show mic in non-password fields so offline voice is always 1-tap discoverable
            // (blue when enabled + Full Access; muted when Full Access or voice setup is needed).
            let hideMic = isSecureEntry
            if micButton.isHidden != hideMic {
                micButton.isHidden = hideMic
            }
            if postCommitMicButton.isHidden != hideMic {
                postCommitMicButton.isHidden = hideMic
            }
            let voiceReady = hasFullAccess && settings.voiceEnabled
            let isDark = traitCollection.userInterfaceStyle == .dark
            let readyBg = UIColor.systemBlue.withAlphaComponent(isDark ? 0.28 : 0.12)
            let mutedBg = isDark ? UIColor.white.withAlphaComponent(0.10) : UIColor.black.withAlphaComponent(0.06)
            for btn in [micButton, postCommitMicButton] {
                btn.tintColor = voiceReady ? .systemBlue : .secondaryLabel
                btn.backgroundColor = voiceReady ? readyBg : mutedBg
            }
            if lastGhostText != effectiveGhost {
                lastGhostText = effectiveGhost
                if !effectiveGhost.isEmpty {
                    let chipTitle = "⇥ \(effectiveGhost)"
                    ghostButton.setTitle(chipTitle, for: .normal)
                    ghostButton.isHidden = false
                    postCommitGhostButton.setTitle(chipTitle, for: .normal)
                    postCommitGhostButton.isHidden = false
                } else {
                    ghostButton.isHidden = true
                    postCommitGhostButton.isHidden = true
                }
            }
            if showPostCommit && currentPostCommitPuncts != postCommitPunctuations {
                currentPostCommitPuncts = postCommitPunctuations
                for (idx, btn) in postCommitPunctButtons.enumerated() {
                    if idx < postCommitPunctuations.count {
                        btn.setTitle(postCommitPunctuations[idx], for: .normal)
                        btn.isHidden = false
                    } else {
                        btn.isHidden = true
                    }
                }
            }
            currentCandidates = []
            lastHighlightedIndex = -1
            lastPreeditText = ""
            return
        }

        if !hintLabel.isHidden {
            hintLabel.isHidden = true
        }
        if lastComposingGhostText != effectiveGhost {
            lastComposingGhostText = effectiveGhost
            if !effectiveGhost.isEmpty {
                composingGhostChip.setTitle("⇥ \(effectiveGhost)", for: .normal)
                composingGhostChip.isHidden = false
            } else {
                composingGhostChip.isHidden = true
            }
        }
        if lastPreeditText != response.preeditText {
            lastPreeditText = response.preeditText
            preeditLabel.text = response.preeditText
        }

        let candidatesChanged = currentCandidates != primaryCandidates || lastHighlightedIndex != response.highlightedIndex
        if candidatesChanged {
            currentCandidates = primaryCandidates
            lastHighlightedIndex = response.highlightedIndex
            rebuildCandidateButtons(candidates: primaryCandidates, highlighted: response.highlightedIndex)
            if scrollView.contentOffset.x != 0 {
                scrollView.setContentOffset(.zero, animated: false)
            }
        }
    }

    func showTransientHint(_ text: String) {
        hintLabel.text = text
        hintLabel.isHidden = false
        ghostButton.isHidden = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 3.0) { [weak self] in
            self?.hintLabel.isHidden = true
        }
    }

    func trimTransientCaches() {
        // Release excess pooled buttons beyond 9 on memory warnings.
        while candidateButtons.count > 9 {
            let btn = candidateButtons.removeLast()
            candidateStack.removeArrangedSubview(btn)
            btn.removeFromSuperview()
        }
    }

    private func rebuildCandidateButtons(candidates: [IndexedCandidate], highlighted: Int) {
        let count = candidates.count
        while candidateButtons.count < count {
            let btn = CandidatePillButton(type: .custom)
            btn.layer.cornerRadius = 8
            btn.titleLabel?.lineBreakMode = .byClipping
            btn.addTarget(self, action: #selector(handleCandidateTap(_:)), for: .touchUpInside)
            candidateButtons.append(btn)
            candidateStack.addArrangedSubview(btn)
        }

        let isDark = traitCollection.userInterfaceStyle == .dark
        let normalTextColor: UIColor = isDark ? .white : .label
        let highlightBg: UIColor = isDark
            ? UIColor.systemBlue.withAlphaComponent(0.32)
            : UIColor.systemBlue.withAlphaComponent(0.14)

        for (idx, btn) in candidateButtons.enumerated() {
            if idx < count {
                let item = candidates[idx]
                if btn.isHidden { btn.isHidden = false }
                btn.tag = item.engineIndex
                let title = item.candidate.text
                if btn.currentTitle != title {
                    btn.setTitle(title, for: .normal)
                }
                let isPrimary = item.engineIndex == highlighted
                btn.titleLabel?.font = isPrimary ? primaryCandidateFont : regularCandidateFont
                btn.setTitleColor(isPrimary ? .systemBlue : normalTextColor, for: .normal)
                btn.backgroundColor = isPrimary ? highlightBg : .clear
            } else if !btn.isHidden {
                btn.isHidden = true
            }
        }
    }

    private func applyTheme() {
        let isDark = traitCollection.userInterfaceStyle == .dark
        backgroundColor = .clear
        separatorLine.backgroundColor = isDark
            ? UIColor.white.withAlphaComponent(0.12)
            : UIColor.black.withAlphaComponent(0.10)

        let pillBg = isDark
            ? UIColor.white.withAlphaComponent(0.12)
            : UIColor.white.withAlphaComponent(0.85)
        let fg: UIColor = isDark ? .white : .label

        for btn in [modeButton, punctButton] {
            btn.backgroundColor = pillBg
            btn.setTitleColor(fg, for: .normal)
        }
        let ghostBg = UIColor.systemBlue.withAlphaComponent(isDark ? 0.28 : 0.14)
        for chip in [ghostButton, composingGhostChip, postCommitGhostButton] {
            chip.backgroundColor = ghostBg
            chip.setTitleColor(.systemBlue, for: .normal)
        }
        for (idx, btn) in postCommitPunctButtons.enumerated() {
            if idx == 0 {
                btn.backgroundColor = ghostBg
                btn.setTitleColor(.systemBlue, for: .normal)
            } else {
                btn.backgroundColor = .clear
                btn.setTitleColor(fg, for: .normal)
            }
        }

        preeditLabel.textColor = isDark ? UIColor.lightGray : UIColor.secondaryLabel
        schemeBadge.textColor = isDark ? UIColor.lightGray : UIColor.secondaryLabel
        hintLabel.textColor = .systemOrange
        expandButton.tintColor = fg
        dismissButton.tintColor = fg
        if !currentCandidates.isEmpty {
            rebuildCandidateButtons(candidates: currentCandidates, highlighted: max(0, lastHighlightedIndex))
        }
    }

    @objc private func handleCandidateTap(_ sender: UIButton) {
        onSelectCandidate?(sender.tag)
    }

    @objc private func handleQuickPunctTap(_ sender: UIButton) {
        let idx = sender.tag
        guard idx >= 0, idx < currentPostCommitPuncts.count else { return }
        onInsertQuickPunctuation?(currentPostCommitPuncts[idx])
    }

    @objc private func handleGhostTap() {
        onAcceptGhost?()
    }

    @objc private func handleExpandTap() {
        onToggleExpandGrid?()
    }

    @objc private func handleModeTap() {
        onToggleEnglish?()
    }

    @objc private func handlePunctTap() {
        onTogglePunctuation?()
    }

    @objc private func handleMicTap() {
        onRequestVoiceDictation?()
    }

    @objc private func handleDismissTap() {
        onDismissKeyboard?()
    }
}

/// Pure UIKit expandable candidate grid overlay covering the keyboard rows when browsing many
/// homophones (`DES-359 §4.2`).
@MainActor
final class CandidateGridOverlayView: UIView {
    var onSelectCandidate: ((Int) -> Void)?
    var onLoadMore: (() -> Void)?
    var onCollapse: (() -> Void)?

    private let scrollView = UIScrollView()
    private let gridStack = UIStackView()
    private let footerBar = UIStackView()
    private let moreButton = UIButton(type: .system)
    private let closeButton = UIButton(type: .system)

    override init(frame: CGRect) {
        super.init(frame: frame)
        setupViews()
        applyTheme()
        registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (self: Self, _) in
            self.applyTheme()
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    private func setupViews() {
        translatesAutoresizingMaskIntoConstraints = false

        scrollView.translatesAutoresizingMaskIntoConstraints = false
        scrollView.contentInsetAdjustmentBehavior = .never
        if #available(iOS 26.0, *) {
            scrollView.topEdgeEffect.isHidden = true
            scrollView.bottomEdgeEffect.isHidden = true
            scrollView.leftEdgeEffect.isHidden = true
            scrollView.rightEdgeEffect.isHidden = true
        }
        addSubview(scrollView)

        gridStack.translatesAutoresizingMaskIntoConstraints = false
        gridStack.axis = .vertical
        gridStack.spacing = 6
        scrollView.addSubview(gridStack)

        footerBar.translatesAutoresizingMaskIntoConstraints = false
        footerBar.axis = .horizontal
        footerBar.distribution = .fillEqually
        footerBar.spacing = 8
        addSubview(footerBar)

        moreButton.setTitle("下一页候选", for: .normal)
        moreButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .medium)
        moreButton.layer.cornerRadius = 8
        moreButton.addTarget(self, action: #selector(handleMore), for: .touchUpInside)

        closeButton.setTitle("返回键盘", for: .normal)
        closeButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .semibold)
        closeButton.layer.cornerRadius = 8
        closeButton.addTarget(self, action: #selector(handleCollapse), for: .touchUpInside)

        footerBar.addArrangedSubview(moreButton)
        footerBar.addArrangedSubview(closeButton)

        NSLayoutConstraint.activate([
            scrollView.topAnchor.constraint(equalTo: topAnchor, constant: 6),
            scrollView.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            scrollView.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -8),
            scrollView.bottomAnchor.constraint(equalTo: footerBar.topAnchor, constant: -6),

            gridStack.topAnchor.constraint(equalTo: scrollView.contentLayoutGuide.topAnchor),
            gridStack.bottomAnchor.constraint(equalTo: scrollView.contentLayoutGuide.bottomAnchor),
            gridStack.leadingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.leadingAnchor),
            gridStack.trailingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.trailingAnchor),
            gridStack.widthAnchor.constraint(equalTo: scrollView.frameLayoutGuide.widthAnchor),

            footerBar.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 10),
            footerBar.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -10),
            footerBar.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -8),
            footerBar.heightAnchor.constraint(equalToConstant: 38),
        ])
    }

    func update(candidates: [ChimeCandidate], hasMorePages: Bool) {
        for sub in gridStack.arrangedSubviews {
            gridStack.removeArrangedSubview(sub)
            sub.removeFromSuperview()
        }
        moreButton.isEnabled = hasMorePages
        moreButton.alpha = hasMorePages ? 1.0 : 0.45

        let isDark = traitCollection.userInterfaceStyle == .dark
        let cellBg = isDark ? UIColor(white: 0.24, alpha: 1.0) : .white
        let fg: UIColor = isDark ? .white : .label

        // PM-24 Bar Exactness: exclude any `Completion` items from the candidate grid while
        // preserving exact engine selection indices in `btn.tag`.
        let filtered: [(engineIndex: Int, candidate: ChimeCandidate)] = candidates
            .enumerated()
            .filter { $0.element.kind.caseInsensitiveCompare("Completion") != .orderedSame }
            .map { ($0.offset, $0.element) }

        let columns = 4
        var idx = 0
        while idx < filtered.count {
            let row = UIStackView()
            row.axis = .horizontal
            row.distribution = .fillEqually
            row.spacing = 6
            for col in 0..<columns {
                let cIdx = idx + col
                if cIdx < filtered.count {
                    let entry = filtered[cIdx]
                    let btn = UIButton(type: .system)
                    btn.tag = entry.engineIndex
                    btn.setTitle(entry.candidate.text, for: .normal)
                    btn.setTitleColor(fg, for: .normal)
                    btn.titleLabel?.font = .systemFont(ofSize: 18, weight: .regular)
                    btn.titleLabel?.adjustsFontSizeToFitWidth = true
                    btn.titleLabel?.minimumScaleFactor = 0.72
                    btn.backgroundColor = cellBg
                    btn.layer.cornerRadius = 8
                    btn.heightAnchor.constraint(equalToConstant: 42).isActive = true
                    btn.addTarget(self, action: #selector(handleCellTap(_:)), for: .touchUpInside)
                    row.addArrangedSubview(btn)
                } else {
                    row.addArrangedSubview(UIView())
                }
            }
            gridStack.addArrangedSubview(row)
            idx += columns
        }
        scrollView.setContentOffset(.zero, animated: false)
    }

    private func applyTheme() {
        let isDark = traitCollection.userInterfaceStyle == .dark
        backgroundColor = isDark
            ? UIColor(white: 0.14, alpha: 1.0)
            : UIColor(red: 0.82, green: 0.84, blue: 0.88, alpha: 1.0)
        let btnBg = isDark ? UIColor(white: 0.26, alpha: 1.0) : .white
        moreButton.backgroundColor = btnBg
        moreButton.setTitleColor(isDark ? .white : .label, for: .normal)
        closeButton.backgroundColor = .systemBlue
        closeButton.setTitleColor(.white, for: .normal)
    }

    @objc private func handleCellTap(_ sender: UIButton) {
        onSelectCandidate?(sender.tag)
    }

    @objc private func handleMore() {
        onLoadMore?()
    }

    @objc private func handleCollapse() {
        onCollapse?()
    }
}
