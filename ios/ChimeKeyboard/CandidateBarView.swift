import UIKit

/// Pure UIKit candidate strip, inline preedit display, quick mode/mic toolbar, and expandable
/// homophone grid overlay (`DES-359 §4.1` — strictly zero SwiftUI to stay under 28 MB Jetsam).
@MainActor
final class CandidateBarView: UIView, UIInputViewAudioFeedback, UIScrollViewDelegate {
    var enableInputClicksWhenVisible: Bool { true }
    var hapticsEnabled: Bool = true

    var onSelectCandidate: ((Int) -> Void)?
    var onRequestMoreCandidates: (() -> Void)?
    var onAcceptGhost: (() -> Void)?
    var onInsertQuickPunctuation: ((String) -> Void)?
    var onToggleExpandGrid: (() -> Void)?
    var onToggleEnglish: (() -> Void)?
    var onTogglePunctuation: (() -> Void)?
    var onRequestVoiceDictation: (() -> Void)?
    var onDismissKeyboard: (() -> Void)?

    /// Scroll view that delivers taps to child buttons on frame 0 without UIKit's 150 ms
    /// `delaysContentTouches` swallow, while still allowing smooth horizontal drags.
    private final class CandidateScrollView: UIScrollView {
        override init(frame: CGRect) {
            super.init(frame: frame)
            delaysContentTouches = false
            canCancelContentTouches = true
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) {
            fatalError("init(coder:) is not supported")
        }

        override func touchesShouldCancel(in view: UIView) -> Bool {
            true
        }
    }

    private let separatorLine = UIView()
    private let preeditLabel = UILabel()
    private let scrollView = CandidateScrollView()
    private let candidateStack = UIStackView()
    private let rightAccessoryStack = UIStackView()
    private var rightAccessoryEmptyWidthConstraint: NSLayoutConstraint?
    private let composingGhostChip = UIButton(type: .system)

    // Post-commit zero-switch smart punctuation + mobile Tab continuation bar (Wave 12b)
    private let postCommitStack = UIStackView()
    private var postCommitPunctButtons: [QuickPunctButton] = []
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
    private let expandDivider = UIView()
    private let expandButton = UIButton(type: .system)
    private let dismissButton = UIButton(type: .system)

    private let impactGenerator = UIImpactFeedbackGenerator(style: .light)

    private struct IndexedCandidate: Equatable {
        let engineIndex: Int
        let candidate: ChimeCandidate
    }

    private final class CandidatePillButton: UIButton {
        var normalBgColor: UIColor = .clear {
            didSet { updateHighlightAppearance() }
        }
        var highlightedBgColor: UIColor = UIColor.label.withAlphaComponent(0.10) {
            didSet { updateHighlightAppearance() }
        }

        override var isHighlighted: Bool {
            didSet { updateHighlightAppearance() }
        }

        private func updateHighlightAppearance() {
            backgroundColor = isHighlighted ? highlightedBgColor : normalBgColor
        }

        override var intrinsicContentSize: CGSize {
            let base = super.intrinsicContentSize
            return CGSize(width: max(50, ceil(base.width) + 26), height: max(32, ceil(base.height) + 4))
        }

        override func point(inside point: CGPoint, with event: UIEvent?) -> Bool {
            // Eliminate inter-candidate dead gaps and extend vertically across the full strip.
            bounds.insetBy(dx: -2, dy: -12).contains(point)
        }
    }

    /// Full-height quick punctuation pill that optically centers bottom-left CJK full-width glyphs
    /// (`，`, `。`, `、`) and expands its touch target to eliminate vertical/horizontal dead zones.
    private final class QuickPunctButton: UIButton {
        private let glyphLabel = UILabel()
        private static let bottomLeftCJKPuncts: Set<String> = ["，", "。", "、"]

        var normalBgColor: UIColor = .clear {
            didSet { updateHighlightAppearance() }
        }
        var highlightedBgColor: UIColor = UIColor.label.withAlphaComponent(0.14) {
            didSet { updateHighlightAppearance() }
        }
        var glyphText: String = "" {
            didSet {
                glyphLabel.text = glyphText
                setNeedsLayout()
            }
        }
        var glyphColor: UIColor = .label {
            didSet { glyphLabel.textColor = glyphColor }
        }
        var glyphFont: UIFont = .systemFont(ofSize: 20, weight: .regular) {
            didSet { glyphLabel.font = glyphFont }
        }

        override var isHighlighted: Bool {
            didSet { updateHighlightAppearance() }
        }

        override init(frame: CGRect) {
            super.init(frame: frame)
            layer.cornerRadius = 10
            glyphLabel.textAlignment = .center
            glyphLabel.isUserInteractionEnabled = false
            addSubview(glyphLabel)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) {
            fatalError("init(coder:) is not supported")
        }

        private func updateHighlightAppearance() {
            backgroundColor = isHighlighted ? highlightedBgColor : normalBgColor
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            if Self.bottomLeftCJKPuncts.contains(glyphText) {
                // Full-width CJK `，`/`。`/`、` glyphs sit in the bottom-left quadrant of their
                // em-square in PingFang SC; nudge optically so ink aligns dead-center in the pill.
                glyphLabel.frame = bounds.offsetBy(dx: 4.5, dy: -3.5)
            } else {
                glyphLabel.frame = bounds
            }
        }

        override func point(inside point: CGPoint, with event: UIEvent?) -> Bool {
            // Cover the entire 56 pt bar height and close inter-button spacing gaps completely.
            bounds.insetBy(dx: -3, dy: -8).contains(point)
        }
    }

    private var candidateButtons: [CandidatePillButton] = []
    private var currentCandidates: [IndexedCandidate] = []
    private var totalCandidateCount: Int = 0
    private var isRequestingMoreCandidates = false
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
    private let regularCandidateFont = UIFont.systemFont(ofSize: 19.5, weight: .regular)
    private let primaryCandidateFont = UIFont.systemFont(ofSize: 19.5, weight: .semibold)

    override init(frame: CGRect) {
        super.init(frame: frame)
        impactGenerator.prepare()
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

    override func hitTest(_ point: CGPoint, with event: UIEvent?) -> UIView? {
        guard !isHidden, isUserInteractionEnabled, alpha > 0.01, bounds.contains(point) else {
            return nil
        }
        // When composing, taps in the thin top preedit strip above the candidate strip fall through
        // cleanly to the candidate directly underneath so the entire 56 pt bar height is live.
        if !scrollView.isHidden,
           point.y < scrollView.frame.minY,
           point.x >= scrollView.frame.minX,
           point.x <= scrollView.frame.maxX
        {
            let mapped = CGPoint(x: point.x - scrollView.frame.minX, y: scrollView.bounds.midY)
            if let hit = scrollView.hitTest(mapped, with: event) {
                return hit
            }
        }
        // When showing post-commit quick punctuation, redirect any vertical margin taps straight
        // into the postCommitStack row so top/bottom edges of the 56 pt bar never swallow taps.
        if !postCommitStack.isHidden,
           (point.y < postCommitStack.frame.minY || point.y > postCommitStack.frame.maxY)
        {
            let mapped = CGPoint(
                x: min(max(point.x - postCommitStack.frame.minX, 1), max(1, postCommitStack.bounds.width - 1)),
                y: postCommitStack.bounds.midY
            )
            if let hit = postCommitStack.hitTest(mapped, with: event) {
                return hit
            }
        }
        return super.hitTest(point, with: event)
    }

    private func setupViews() {
        translatesAutoresizingMaskIntoConstraints = false

        separatorLine.translatesAutoresizingMaskIntoConstraints = false
        addSubview(separatorLine)

        preeditLabel.translatesAutoresizingMaskIntoConstraints = false
        preeditLabel.font = .monospacedSystemFont(ofSize: 12, weight: .medium)
        preeditLabel.lineBreakMode = .byTruncatingHead
        preeditLabel.isUserInteractionEnabled = false
        preeditLabel.setContentHuggingPriority(.init(200), for: .horizontal)
        preeditLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        preeditLabel.isHidden = true
        addSubview(preeditLabel)

        scrollView.translatesAutoresizingMaskIntoConstraints = false
        scrollView.delegate = self
        scrollView.showsHorizontalScrollIndicator = false
        scrollView.showsVerticalScrollIndicator = false
        scrollView.alwaysBounceHorizontal = true
        scrollView.alwaysBounceVertical = false
        scrollView.bounces = true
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
        candidateStack.spacing = 2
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

        // Post-commit smart punctuation + mobile Tab continuation bar (generous 44 pt HIG targets).
        postCommitStack.translatesAutoresizingMaskIntoConstraints = false
        postCommitStack.axis = .horizontal
        postCommitStack.alignment = .center
        postCommitStack.spacing = 4
        postCommitStack.isHidden = true
        addSubview(postCommitStack)

        for idx in 0..<5 {
            let btn = QuickPunctButton(type: .custom)
            btn.tag = idx
            btn.glyphFont = .systemFont(ofSize: 20, weight: idx == 0 ? .semibold : .regular)
            btn.setContentHuggingPriority(.required, for: .horizontal)
            btn.setContentCompressionResistancePriority(.required, for: .horizontal)
            btn.widthAnchor.constraint(greaterThanOrEqualToConstant: idx == 0 ? 46 : 44).isActive = true
            btn.heightAnchor.constraint(equalToConstant: 38).isActive = true
            btn.addTarget(self, action: #selector(handleQuickPunctTap(_:)), for: .touchUpInside)
            postCommitPunctButtons.append(btn)
            postCommitStack.addArrangedSubview(btn)
        }

        let postCommitSpacer = UIView()
        postCommitSpacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        postCommitSpacer.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        postCommitStack.addArrangedSubview(postCommitSpacer)

        var pcGhostCfg = UIButton.Configuration.plain()
        pcGhostCfg.contentInsets = NSDirectionalEdgeInsets(top: 6, leading: 10, bottom: 6, trailing: 10)
        pcGhostCfg.titleLineBreakMode = .byTruncatingTail
        postCommitGhostButton.configuration = pcGhostCfg
        postCommitGhostButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .semibold)
        postCommitGhostButton.layer.cornerRadius = 10
        postCommitGhostButton.setContentCompressionResistancePriority(.init(240), for: .horizontal)
        postCommitGhostButton.isHidden = true
        postCommitGhostButton.addTarget(self, action: #selector(handleGhostTap), for: .touchUpInside)
        postCommitStack.addArrangedSubview(postCommitGhostButton)

        postCommitMicButton.configuration = micCfg
        postCommitMicButton.layer.cornerRadius = 15
        postCommitMicButton.setContentCompressionResistancePriority(.required, for: .horizontal)
        postCommitMicButton.setContentHuggingPriority(.required, for: .horizontal)
        postCommitMicButton.accessibilityLabel = "Chime 离线语音听写"
        postCommitMicButton.addTarget(self, action: #selector(handleMicTap), for: .touchUpInside)
        postCommitStack.addArrangedSubview(postCommitMicButton)

        rightAccessoryStack.translatesAutoresizingMaskIntoConstraints = false
        rightAccessoryStack.axis = .horizontal
        rightAccessoryStack.alignment = .center
        rightAccessoryStack.spacing = 4
        rightAccessoryStack.setContentHuggingPriority(.required, for: .horizontal)
        rightAccessoryStack.setContentCompressionResistancePriority(.required, for: .horizontal)
        rightAccessoryStack.isHidden = true
        addSubview(rightAccessoryStack)

        expandDivider.translatesAutoresizingMaskIntoConstraints = false
        expandDivider.isHidden = true

        expandButton.translatesAutoresizingMaskIntoConstraints = false
        let chevronCfg = UIImage.SymbolConfiguration(pointSize: 16, weight: .semibold)
        expandButton.setImage(
            UIImage(systemName: "chevron.down", withConfiguration: chevronCfg),
            for: .normal
        )
        expandButton.accessibilityLabel = "展开更多候选"
        expandButton.isHidden = true
        expandButton.addTarget(self, action: #selector(handleExpandTap), for: .touchUpInside)

        rightAccessoryStack.addArrangedSubview(composingGhostChip)
        rightAccessoryStack.addArrangedSubview(expandDivider)
        rightAccessoryStack.addArrangedSubview(expandButton)

        let emptyAccessoryWidth = rightAccessoryStack.widthAnchor.constraint(equalToConstant: 0)
        emptyAccessoryWidth.isActive = true
        rightAccessoryEmptyWidthConstraint = emptyAccessoryWidth

        NSLayoutConstraint.activate([
            separatorLine.topAnchor.constraint(equalTo: topAnchor),
            separatorLine.leadingAnchor.constraint(equalTo: leadingAnchor),
            separatorLine.trailingAnchor.constraint(equalTo: trailingAnchor),
            separatorLine.heightAnchor.constraint(equalToConstant: 0.5),

            preeditLabel.topAnchor.constraint(equalTo: topAnchor, constant: 1),
            preeditLabel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 10),
            preeditLabel.trailingAnchor.constraint(equalTo: rightAccessoryStack.leadingAnchor, constant: -6),
            preeditLabel.heightAnchor.constraint(equalToConstant: 12),

            scrollView.topAnchor.constraint(equalTo: preeditLabel.bottomAnchor, constant: 0),
            scrollView.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 4),
            scrollView.trailingAnchor.constraint(equalTo: rightAccessoryStack.leadingAnchor, constant: -4),
            scrollView.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -1),

            candidateStack.topAnchor.constraint(equalTo: scrollView.contentLayoutGuide.topAnchor),
            candidateStack.bottomAnchor.constraint(equalTo: scrollView.contentLayoutGuide.bottomAnchor),
            candidateStack.leadingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.leadingAnchor),
            candidateStack.trailingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.trailingAnchor),
            candidateStack.heightAnchor.constraint(equalTo: scrollView.frameLayoutGuide.heightAnchor),

            rightAccessoryStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -4),
            rightAccessoryStack.centerYAnchor.constraint(equalTo: centerYAnchor),
            composingGhostChip.widthAnchor.constraint(lessThanOrEqualToConstant: 148),
            expandDivider.widthAnchor.constraint(equalToConstant: 0.5),
            expandDivider.heightAnchor.constraint(equalToConstant: 22),
            expandButton.widthAnchor.constraint(equalToConstant: 40),
            expandButton.heightAnchor.constraint(equalToConstant: 40),

            toolbarStack.topAnchor.constraint(equalTo: topAnchor, constant: 4),
            toolbarStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),
            toolbarStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 10),
            toolbarStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -10),

            postCommitStack.topAnchor.constraint(equalTo: topAnchor, constant: 4),
            postCommitStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),
            postCommitStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 6),
            postCommitStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -6),

            ghostButton.widthAnchor.constraint(lessThanOrEqualToConstant: 196),
            postCommitGhostButton.widthAnchor.constraint(lessThanOrEqualToConstant: 112),
            micButton.heightAnchor.constraint(equalToConstant: 32),
            postCommitMicButton.heightAnchor.constraint(equalToConstant: 32),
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
        candidates allLoadedCandidates: [ChimeCandidate]? = nil,
        totalCandidates: Int? = nil,
        settings: ChimeSharedSettings,
        isSecureEntry: Bool,
        isGridExpanded: Bool,
        hasFullAccess: Bool = true,
        postCommitPunctuations: [String] = []
    ) {
        self.isSecureEntry = isSecureEntry
        self.voiceEnabled = settings.voiceEnabled
        self.isGridExpanded = isGridExpanded
        self.isRequestingMoreCandidates = false

        let sourceCandidates = allLoadedCandidates ?? response.candidates
        let effectiveTotal = max(totalCandidates ?? response.totalCandidates, sourceCandidates.count)
        self.totalCandidateCount = effectiveTotal

        // PM-24 Bar Exactness: ghost/completion suggestions NEVER enter primary candidate cells;
        // filter any `Completion` items out of primary cells and isolate them strictly in the
        // dedicated right-side ghost chip.
        var primaryCandidates: [IndexedCandidate] = []
        primaryCandidates.reserveCapacity(sourceCandidates.count)
        var completionFallbackGhost = ""
        for (idx, candidate) in sourceCandidates.enumerated() {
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

        let shouldHideExpand = !isComposing || effectiveTotal <= 3
        if expandButton.isHidden != shouldHideExpand {
            expandButton.isHidden = shouldHideExpand
        }
        if expandDivider.isHidden != shouldHideExpand {
            expandDivider.isHidden = shouldHideExpand
        }
        if lastExpandedIconState != isGridExpanded {
            lastExpandedIconState = isGridExpanded
            expandButton.setImage(isGridExpanded ? chevronUpImage : chevronDownImage, for: .normal)
            expandButton.accessibilityLabel = isGridExpanded ? "收起候选网格" : "展开更多候选"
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
            if showPostCommit {
                let maxVisiblePuncts = postCommitGhostButton.isHidden ? 5 : 4
                let punctsChanged = currentPostCommitPuncts != postCommitPunctuations
                if punctsChanged {
                    currentPostCommitPuncts = postCommitPunctuations
                }
                for (idx, btn) in postCommitPunctButtons.enumerated() {
                    if idx < min(postCommitPunctuations.count, maxVisiblePuncts) {
                        let mark = postCommitPunctuations[idx]
                        if btn.glyphText != mark {
                            btn.glyphText = mark
                            btn.accessibilityLabel = mark
                        }
                        if btn.isHidden { btn.isHidden = false }
                    } else if !btn.isHidden {
                        btn.isHidden = true
                    }
                }
            }
            rightAccessoryEmptyWidthConstraint?.isActive = true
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
        // Keep `rightAccessoryStack` pinned at 0 width whenever both its subviews are hidden so
        // `preeditLabel`'s hugging priority can NEVER collapse `scrollView` and clip a single candidate.
        let accessoryEmpty = composingGhostChip.isHidden && expandButton.isHidden
        if rightAccessoryEmptyWidthConstraint?.isActive != accessoryEmpty {
            rightAccessoryEmptyWidthConstraint?.isActive = accessoryEmpty
        }

        let preeditChanged = lastPreeditText != response.preeditText
        if preeditChanged {
            lastPreeditText = response.preeditText
            preeditLabel.text = response.preeditText
        }

        let candidatesChanged = currentCandidates != primaryCandidates || lastHighlightedIndex != response.highlightedIndex
        if candidatesChanged {
            // Preserve the user's horizontal scroll offset when lazily appending more candidates
            // for the same preedit; reset to `.zero` only on new keystrokes or prefix changes.
            let isPureAppend = !preeditChanged
                && !currentCandidates.isEmpty
                && primaryCandidates.count > currentCandidates.count
                && lastHighlightedIndex == response.highlightedIndex
                && zip(currentCandidates, primaryCandidates).allSatisfy { $0 == $1 }
            currentCandidates = primaryCandidates
            lastHighlightedIndex = response.highlightedIndex
            rebuildCandidateButtons(candidates: primaryCandidates, highlighted: response.highlightedIndex)
            if !isPureAppend && scrollView.contentOffset != .zero {
                scrollView.setContentOffset(.zero, animated: false)
            }
        }
    }

    func scrollViewDidScroll(_ scrollView: UIScrollView) {
        guard scrollView === self.scrollView,
              !scrollView.isHidden,
              !isGridExpanded,
              !isRequestingMoreCandidates,
              currentCandidates.count < totalCandidateCount
        else { return }
        let contentWidth = scrollView.contentSize.width
        let visibleWidth = scrollView.bounds.width
        guard contentWidth > 0, visibleWidth > 0 else { return }
        if scrollView.contentOffset.x + visibleWidth >= contentWidth - 140 {
            isRequestingMoreCandidates = true
            onRequestMoreCandidates?()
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
        // Release excess pooled buttons beyond 24 on memory warnings.
        while candidateButtons.count > 24 {
            let btn = candidateButtons.removeLast()
            candidateStack.removeArrangedSubview(btn)
            btn.removeFromSuperview()
        }
    }

    private func rebuildCandidateButtons(candidates: [IndexedCandidate], highlighted: Int) {
        let count = candidates.count
        while candidateButtons.count < count {
            let btn = CandidatePillButton(type: .custom)
            btn.layer.cornerRadius = 9
            btn.contentHorizontalAlignment = .center
            btn.titleLabel?.lineBreakMode = .byTruncatingTail
            btn.setContentHuggingPriority(.required, for: .horizontal)
            btn.setContentCompressionResistancePriority(.required, for: .horizontal)
            btn.addTarget(self, action: #selector(handleCandidateTap(_:)), for: .touchUpInside)
            candidateButtons.append(btn)
            candidateStack.addArrangedSubview(btn)
        }

        let isDark = traitCollection.userInterfaceStyle == .dark
        let normalTextColor: UIColor = isDark ? .white : .label
        let highlightBg: UIColor = isDark
            ? UIColor.systemBlue.withAlphaComponent(0.32)
            : UIColor.systemBlue.withAlphaComponent(0.14)
        let pressedNormalBg: UIColor = isDark
            ? UIColor.white.withAlphaComponent(0.16)
            : UIColor.black.withAlphaComponent(0.08)
        let pressedPrimaryBg: UIColor = isDark
            ? UIColor.systemBlue.withAlphaComponent(0.48)
            : UIColor.systemBlue.withAlphaComponent(0.24)

        for (idx, btn) in candidateButtons.enumerated() {
            if idx < count {
                let item = candidates[idx]
                if btn.isHidden { btn.isHidden = false }
                btn.tag = item.engineIndex
                let isPrimary = item.engineIndex == highlighted
                let targetFont = isPrimary ? primaryCandidateFont : regularCandidateFont
                let fontChanged = btn.titleLabel?.font != targetFont
                if fontChanged {
                    btn.titleLabel?.font = targetFont
                }
                let title = item.candidate.text
                let titleChanged = btn.currentTitle != title
                if titleChanged {
                    btn.setTitle(title, for: .normal)
                }
                if titleChanged || fontChanged {
                    btn.invalidateIntrinsicContentSize()
                }
                btn.setTitleColor(isPrimary ? .systemBlue : normalTextColor, for: .normal)
                btn.normalBgColor = isPrimary ? highlightBg : .clear
                btn.highlightedBgColor = isPrimary ? pressedPrimaryBg : pressedNormalBg
            } else if !btn.isHidden {
                btn.isHidden = true
            }
        }
        candidateStack.setNeedsLayout()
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
        let ghostPressedBg = UIColor.systemBlue.withAlphaComponent(isDark ? 0.44 : 0.24)
        let secondaryPunctBg = isDark
            ? UIColor.white.withAlphaComponent(0.09)
            : UIColor.black.withAlphaComponent(0.05)
        let secondaryPunctPressedBg = isDark
            ? UIColor.white.withAlphaComponent(0.20)
            : UIColor.black.withAlphaComponent(0.13)

        for chip in [ghostButton, composingGhostChip, postCommitGhostButton] {
            chip.backgroundColor = ghostBg
            chip.setTitleColor(.systemBlue, for: .normal)
        }
        for (idx, btn) in postCommitPunctButtons.enumerated() {
            if idx == 0 {
                btn.normalBgColor = ghostBg
                btn.highlightedBgColor = ghostPressedBg
                btn.glyphColor = .systemBlue
            } else {
                btn.normalBgColor = secondaryPunctBg
                btn.highlightedBgColor = secondaryPunctPressedBg
                btn.glyphColor = fg
            }
        }

        preeditLabel.textColor = isDark ? UIColor.lightGray : UIColor.secondaryLabel
        schemeBadge.textColor = isDark ? UIColor.lightGray : UIColor.secondaryLabel
        hintLabel.textColor = .systemOrange
        expandDivider.backgroundColor = isDark
            ? UIColor.white.withAlphaComponent(0.16)
            : UIColor.black.withAlphaComponent(0.14)
        expandButton.tintColor = fg
        dismissButton.tintColor = fg
        if !currentCandidates.isEmpty {
            rebuildCandidateButtons(candidates: currentCandidates, highlighted: max(0, lastHighlightedIndex))
        }
    }

    private func fireTapFeedback() {
        UIDevice.current.playInputClick()
        if hapticsEnabled {
            impactGenerator.impactOccurred(intensity: 0.34)
            impactGenerator.prepare()
        }
    }

    @objc private func handleCandidateTap(_ sender: UIButton) {
        fireTapFeedback()
        onSelectCandidate?(sender.tag)
    }

    @objc private func handleQuickPunctTap(_ sender: UIButton) {
        let idx = sender.tag
        guard idx >= 0, idx < currentPostCommitPuncts.count else { return }
        fireTapFeedback()
        onInsertQuickPunctuation?(currentPostCommitPuncts[idx])
    }

    @objc private func handleGhostTap() {
        fireTapFeedback()
        onAcceptGhost?()
    }

    @objc private func handleExpandTap() {
        fireTapFeedback()
        onToggleExpandGrid?()
    }

    @objc private func handleModeTap() {
        fireTapFeedback()
        onToggleEnglish?()
    }

    @objc private func handlePunctTap() {
        fireTapFeedback()
        onTogglePunctuation?()
    }

    @objc private func handleMicTap() {
        fireTapFeedback()
        onRequestVoiceDictation?()
    }

    @objc private func handleDismissTap() {
        onDismissKeyboard?()
    }
}

/// Native Apple iOS-style expandable candidate overlay (`UICollectionView` adaptive row-filled
/// vertical scrolling grid — zero manual "Next Page" buttons, O(1) cell reuse under Jetsam).
@MainActor
final class CandidateGridOverlayView: UIView,
    UICollectionViewDataSource,
    UICollectionViewDelegate,
    UIInputViewAudioFeedback
{
    var enableInputClicksWhenVisible: Bool { true }
    var hapticsEnabled: Bool = true

    var onSelectCandidate: ((Int) -> Void)?
    var onRequestMoreCandidates: (() -> Void)?

    private struct GridEntry: Equatable {
        let engineIndex: Int
        let text: String
    }

    /// Adaptive row-packed layout matching Apple's native iOS Pinyin expanded candidate sheet:
    /// single characters pack 6-per-row (full-width edge-to-edge), multi-character phrases span
    /// the needed number of grid columns, and every completed row expands cleanly to fill 100% of
    /// the keyboard width with hairline separators.
    private final class AdaptiveCandidateGridLayout: UICollectionViewLayout {
        var texts: [String] = [] {
            didSet { invalidateLayout() }
        }
        var cellFont: UIFont = .systemFont(ofSize: 20, weight: .regular)

        private var cachedAttributes: [UICollectionViewLayoutAttributes] = []
        private var contentHeight: CGFloat = 0
        private var lastLayoutWidth: CGFloat = 0

        override func prepare() {
            super.prepare()
            guard let collectionView else { return }
            let totalWidth = collectionView.bounds.width
            guard totalWidth > 1 else { return }
            lastLayoutWidth = totalWidth

            cachedAttributes.removeAll(keepingCapacity: true)
            let baseColumns = totalWidth >= 460 ? 8 : 6
            let baseCellWidth = floor(totalWidth / CGFloat(baseColumns))
            let rowHeight: CGFloat = 44
            let fontAttrs: [NSAttributedString.Key: Any] = [.font: cellFont]

            struct PendingItem {
                let index: Int
                let spanCols: Int
            }

            var currentRow: [PendingItem] = []
            var currentCols = 0
            var y: CGFloat = 0

            func flushRow(fillFullWidth: Bool) {
                guard !currentRow.isEmpty else { return }
                let rowCols = max(1, currentCols)
                var x: CGFloat = 0
                for (pos, item) in currentRow.enumerated() {
                    let isLast = pos == currentRow.count - 1
                    let width: CGFloat
                    if fillFullWidth {
                        if isLast {
                            width = max(baseCellWidth, totalWidth - x)
                        } else {
                            width = floor(totalWidth * CGFloat(item.spanCols) / CGFloat(rowCols))
                        }
                    } else {
                        width = min(totalWidth - x, baseCellWidth * CGFloat(item.spanCols))
                    }
                    let indexPath = IndexPath(item: item.index, section: 0)
                    let attr = UICollectionViewLayoutAttributes(forCellWith: indexPath)
                    attr.frame = CGRect(x: x, y: y, width: width, height: rowHeight)
                    cachedAttributes.append(attr)
                    x += width
                }
                y += rowHeight
                currentRow.removeAll(keepingCapacity: true)
                currentCols = 0
            }

            for (idx, text) in texts.enumerated() {
                let textWidth = ceil((text as NSString).size(withAttributes: fontAttrs).width) + 20
                let neededCols = max(1, min(baseColumns, Int(ceil(textWidth / baseCellWidth))))
                if currentCols + neededCols > baseColumns && !currentRow.isEmpty {
                    flushRow(fillFullWidth: true)
                }
                currentRow.append(PendingItem(index: idx, spanCols: neededCols))
                currentCols += neededCols
                if currentCols >= baseColumns {
                    flushRow(fillFullWidth: true)
                }
            }
            if !currentRow.isEmpty {
                flushRow(fillFullWidth: false)
            }
            contentHeight = y
        }

        override var collectionViewContentSize: CGSize {
            CGSize(width: max(lastLayoutWidth, collectionView?.bounds.width ?? 0), height: contentHeight)
        }

        override func layoutAttributesForElements(in rect: CGRect) -> [UICollectionViewLayoutAttributes]? {
            cachedAttributes.filter { $0.frame.intersects(rect) }
        }

        override func layoutAttributesForItem(at indexPath: IndexPath) -> UICollectionViewLayoutAttributes? {
            guard indexPath.item >= 0, indexPath.item < cachedAttributes.count else { return nil }
            return cachedAttributes[indexPath.item]
        }

        override func shouldInvalidateLayout(forBoundsChange newBounds: CGRect) -> Bool {
            abs(newBounds.width - lastLayoutWidth) > 0.5
        }
    }

    private final class CandidateGridCell: UICollectionViewCell {
        static let reuseID = "ChimeCandidateGridCell"

        private let titleLabel = UILabel()
        private let rightHairline = UIView()
        private let bottomHairline = UIView()

        var normalBgColor: UIColor = .clear {
            didSet { updateHighlight() }
        }
        var pressedBgColor: UIColor = UIColor.label.withAlphaComponent(0.12) {
            didSet { updateHighlight() }
        }

        override var isHighlighted: Bool {
            didSet { updateHighlight() }
        }

        override init(frame: CGRect) {
            super.init(frame: frame)
            titleLabel.translatesAutoresizingMaskIntoConstraints = false
            titleLabel.textAlignment = .center
            titleLabel.font = .systemFont(ofSize: 20, weight: .regular)
            titleLabel.adjustsFontSizeToFitWidth = true
            titleLabel.minimumScaleFactor = 0.72
            contentView.addSubview(titleLabel)

            rightHairline.translatesAutoresizingMaskIntoConstraints = false
            bottomHairline.translatesAutoresizingMaskIntoConstraints = false
            contentView.addSubview(rightHairline)
            contentView.addSubview(bottomHairline)

            NSLayoutConstraint.activate([
                titleLabel.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 6),
                titleLabel.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -6),
                titleLabel.centerYAnchor.constraint(equalTo: contentView.centerYAnchor),

                rightHairline.topAnchor.constraint(equalTo: contentView.topAnchor),
                rightHairline.bottomAnchor.constraint(equalTo: contentView.bottomAnchor),
                rightHairline.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
                rightHairline.widthAnchor.constraint(equalToConstant: 0.5),

                bottomHairline.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
                bottomHairline.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
                bottomHairline.bottomAnchor.constraint(equalTo: contentView.bottomAnchor),
                bottomHairline.heightAnchor.constraint(equalToConstant: 0.5),
            ])
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) {
            fatalError("init(coder:) is not supported")
        }

        func configure(text: String, isPrimary: Bool, isDark: Bool) {
            titleLabel.text = text
            titleLabel.font = .systemFont(ofSize: 20, weight: isPrimary ? .semibold : .regular)
            titleLabel.textColor = isPrimary ? .systemBlue : (isDark ? .white : .label)
            normalBgColor = .clear
            pressedBgColor = isDark
                ? UIColor.white.withAlphaComponent(0.16)
                : UIColor.black.withAlphaComponent(0.10)
            let hairlineColor = isDark
                ? UIColor.white.withAlphaComponent(0.12)
                : UIColor.black.withAlphaComponent(0.10)
            rightHairline.backgroundColor = hairlineColor
            bottomHairline.backgroundColor = hairlineColor
        }

        private func updateHighlight() {
            contentView.backgroundColor = isHighlighted ? pressedBgColor : normalBgColor
        }
    }

    private let layout = AdaptiveCandidateGridLayout()
    private lazy var collectionView = UICollectionView(frame: .zero, collectionViewLayout: layout)
    private let topDivider = UIView()
    private let impactGenerator = UIImpactFeedbackGenerator(style: .light)

    private var entries: [GridEntry] = []
    private var highlightedEngineIndex: Int = 0
    private var totalCandidateCount: Int = 0
    private var isRequestingMore = false

    override init(frame: CGRect) {
        super.init(frame: frame)
        impactGenerator.prepare()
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

        topDivider.translatesAutoresizingMaskIntoConstraints = false
        addSubview(topDivider)

        collectionView.translatesAutoresizingMaskIntoConstraints = false
        collectionView.backgroundColor = .clear
        collectionView.alwaysBounceVertical = true
        collectionView.showsVerticalScrollIndicator = true
        collectionView.showsHorizontalScrollIndicator = false
        collectionView.delaysContentTouches = false
        collectionView.canCancelContentTouches = true
        collectionView.contentInsetAdjustmentBehavior = .never
        if #available(iOS 26.0, *) {
            collectionView.topEdgeEffect.isHidden = true
            collectionView.bottomEdgeEffect.isHidden = true
            collectionView.leftEdgeEffect.isHidden = true
            collectionView.rightEdgeEffect.isHidden = true
        }
        collectionView.dataSource = self
        collectionView.delegate = self
        collectionView.register(
            CandidateGridCell.self,
            forCellWithReuseIdentifier: CandidateGridCell.reuseID
        )
        addSubview(collectionView)

        NSLayoutConstraint.activate([
            topDivider.topAnchor.constraint(equalTo: topAnchor),
            topDivider.leadingAnchor.constraint(equalTo: leadingAnchor),
            topDivider.trailingAnchor.constraint(equalTo: trailingAnchor),
            topDivider.heightAnchor.constraint(equalToConstant: 0.5),

            collectionView.topAnchor.constraint(equalTo: topDivider.bottomAnchor),
            collectionView.leadingAnchor.constraint(equalTo: leadingAnchor),
            collectionView.trailingAnchor.constraint(equalTo: trailingAnchor),
            collectionView.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
    }

    func update(
        candidates: [ChimeCandidate],
        totalCandidates: Int,
        highlightedIndex: Int = 0,
        resetScroll: Bool
    ) {
        isRequestingMore = false
        highlightedEngineIndex = highlightedIndex
        totalCandidateCount = max(totalCandidates, candidates.count)

        // PM-24 Bar Exactness: exclude any `Completion` items while keeping exact global indices.
        var filtered: [GridEntry] = []
        filtered.reserveCapacity(candidates.count)
        for (idx, candidate) in candidates.enumerated() {
            if candidate.kind.caseInsensitiveCompare("Completion") == .orderedSame {
                continue
            }
            filtered.append(GridEntry(engineIndex: idx, text: candidate.text))
        }

        let isPureAppend = !resetScroll
            && !entries.isEmpty
            && filtered.count > entries.count
            && zip(entries, filtered).allSatisfy { $0 == $1 }

        let prevCount = entries.count
        entries = filtered
        layout.texts = filtered.map(\.text)

        if isPureAppend {
            let newPaths = (prevCount..<filtered.count).map { IndexPath(item: $0, section: 0) }
            UIView.performWithoutAnimation {
                collectionView.insertItems(at: newPaths)
            }
        } else {
            collectionView.reloadData()
            if resetScroll {
                collectionView.setContentOffset(.zero, animated: false)
            }
        }
    }

    private func applyTheme() {
        let isDark = traitCollection.userInterfaceStyle == .dark
        backgroundColor = isDark
            ? UIColor(white: 0.14, alpha: 0.96)
            : UIColor(red: 0.87, green: 0.89, blue: 0.92, alpha: 0.96)
        topDivider.backgroundColor = isDark
            ? UIColor.white.withAlphaComponent(0.14)
            : UIColor.black.withAlphaComponent(0.12)
        collectionView.reloadData()
    }

    func collectionView(_ collectionView: UICollectionView, numberOfItemsInSection section: Int) -> Int {
        entries.count
    }

    func collectionView(
        _ collectionView: UICollectionView,
        cellForItemAt indexPath: IndexPath
    ) -> UICollectionViewCell {
        guard let cell = collectionView.dequeueReusableCell(
            withReuseIdentifier: CandidateGridCell.reuseID,
            for: indexPath
        ) as? CandidateGridCell else {
            return UICollectionViewCell()
        }
        let entry = entries[indexPath.item]
        let isDark = traitCollection.userInterfaceStyle == .dark
        cell.configure(
            text: entry.text,
            isPrimary: entry.engineIndex == highlightedEngineIndex,
            isDark: isDark
        )
        return cell
    }

    func collectionView(_ collectionView: UICollectionView, didSelectItemAt indexPath: IndexPath) {
        collectionView.deselectItem(at: indexPath, animated: false)
        guard indexPath.item >= 0, indexPath.item < entries.count else { return }
        UIDevice.current.playInputClick()
        if hapticsEnabled {
            impactGenerator.impactOccurred(intensity: 0.34)
            impactGenerator.prepare()
        }
        onSelectCandidate?(entries[indexPath.item].engineIndex)
    }

    func scrollViewDidScroll(_ scrollView: UIScrollView) {
        guard scrollView === collectionView,
              !isHidden,
              !isRequestingMore,
              entries.count < totalCandidateCount
        else { return }
        let contentHeight = scrollView.contentSize.height
        let visibleHeight = scrollView.bounds.height
        guard contentHeight > 0, visibleHeight > 0 else { return }
        if scrollView.contentOffset.y + visibleHeight >= contentHeight - 200 {
            isRequestingMore = true
            onRequestMoreCandidates?()
        }
    }
}
