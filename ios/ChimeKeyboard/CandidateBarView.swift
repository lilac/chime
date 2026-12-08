import UIKit

/// Pure UIKit candidate strip, inline preedit display, quick mode/mic toolbar, and expandable
/// homophone grid overlay (`DES-359 §4.1` — strictly zero SwiftUI to stay under 28 MB Jetsam).
@MainActor
final class CandidateBarView: UIView,
    UIInputViewAudioFeedback,
    UICollectionViewDataSource,
    UICollectionViewDelegate
{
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

    private struct IndexedCandidate: Equatable {
        let engineIndex: Int
        let candidate: ChimeCandidate
    }

    /// Precomputed-frame horizontal flow layout for the candidate strip: O(1) cell reuse, zero
    /// per-cell Auto Layout constraints, and 0 layout work per scroll frame for locked 120 Hz
    /// ProMotion inertia matching Apple's native iOS Pinyin candidate bar.
    private final class HorizontalCandidateStripLayout: UICollectionViewLayout {
        var texts: [String] = [] {
            didSet { invalidateLayout() }
        }
        var highlightedPosition: Int = 0 {
            didSet {
                if oldValue != highlightedPosition {
                    invalidateLayout()
                }
            }
        }
        var regularFont: UIFont = .systemFont(ofSize: 20, weight: .regular)
        var primaryFont: UIFont = .systemFont(ofSize: 20, weight: .semibold)

        private var cachedAttributes: [UICollectionViewLayoutAttributes] = []
        private var contentWidth: CGFloat = 0
        private var lastLayoutHeight: CGFloat = 0

        override func prepare() {
            super.prepare()
            guard let collectionView else { return }
            let height = max(1, collectionView.bounds.height)
            lastLayoutHeight = height
            cachedAttributes.removeAll(keepingCapacity: true)
            cachedAttributes.reserveCapacity(texts.count)

            let regularAttrs: [NSAttributedString.Key: Any] = [.font: regularFont]
            let primaryAttrs: [NSAttributedString.Key: Any] = [.font: primaryFont]
            let leadingInset: CGFloat = 6
            let trailingInset: CGFloat = 14
            let spacing: CGFloat = 2

            var x = leadingInset
            for (idx, text) in texts.enumerated() {
                let attrs = (idx == highlightedPosition) ? primaryAttrs : regularAttrs
                let textWidth = ceil((text as NSString).size(withAttributes: attrs).width)
                // Generous minimum width (48 pt) keeps single CJK characters comfortable to scan
                // and tap (6-7 visible per iPhone width, matching Apple native Pinyin).
                let cellWidth = max(48, textWidth + 24)
                let attr = UICollectionViewLayoutAttributes(forCellWith: IndexPath(item: idx, section: 0))
                attr.frame = CGRect(x: x, y: 0, width: cellWidth, height: height)
                cachedAttributes.append(attr)
                x += cellWidth + spacing
            }
            contentWidth = texts.isEmpty ? 0 : (x - spacing + trailingInset)
        }

        override var collectionViewContentSize: CGSize {
            CGSize(width: contentWidth, height: max(lastLayoutHeight, collectionView?.bounds.height ?? 0))
        }

        override func layoutAttributesForElements(in rect: CGRect) -> [UICollectionViewLayoutAttributes]? {
            guard !cachedAttributes.isEmpty else { return nil }
            // Binary search for the first cell whose maxX >= rect.minX (frames are strictly sorted by x).
            var lo = 0
            var hi = cachedAttributes.count
            while lo < hi {
                let mid = (lo + hi) >> 1
                if cachedAttributes[mid].frame.maxX < rect.minX {
                    lo = mid + 1
                } else {
                    hi = mid
                }
            }
            var result: [UICollectionViewLayoutAttributes] = []
            var idx = lo
            while idx < cachedAttributes.count {
                let attr = cachedAttributes[idx]
                if attr.frame.minX > rect.maxX { break }
                if attr.frame.intersects(rect) {
                    result.append(attr)
                }
                idx += 1
            }
            return result
        }

        override func layoutAttributesForItem(at indexPath: IndexPath) -> UICollectionViewLayoutAttributes? {
            guard indexPath.item >= 0, indexPath.item < cachedAttributes.count else { return nil }
            return cachedAttributes[indexPath.item]
        }

        override func shouldInvalidateLayout(forBoundsChange newBounds: CGRect) -> Bool {
            abs(newBounds.height - lastLayoutHeight) > 0.5
        }
    }

    /// Reusable candidate strip cell whose hit region spans the full 48 pt bar height while its
    /// pill & label sit cleanly in the lower 34 pt band underneath the floating pinyin preedit.
    private final class HorizontalCandidateCell: UICollectionViewCell {
        static let reuseID = "ChimeHorizontalCandidateCell"

        private let pillView = UIView()
        private let titleLabel = UILabel()
        private var normalBgColor: UIColor = .clear
        private var pressedBgColor: UIColor = UIColor.label.withAlphaComponent(0.10)

        override var isHighlighted: Bool {
            didSet {
                pillView.backgroundColor = isHighlighted ? pressedBgColor : normalBgColor
            }
        }

        override init(frame: CGRect) {
            super.init(frame: frame)
            pillView.layer.cornerRadius = 8
            pillView.isUserInteractionEnabled = false
            contentView.addSubview(pillView)

            titleLabel.textAlignment = .center
            titleLabel.lineBreakMode = .byTruncatingTail
            titleLabel.isUserInteractionEnabled = false
            contentView.addSubview(titleLabel)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) {
            fatalError("init(coder:) is not supported")
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            let topBand: CGFloat = 13
            let pillFrame = CGRect(
                x: 1,
                y: topBand,
                width: max(0, contentView.bounds.width - 2),
                height: max(0, contentView.bounds.height - topBand - 2)
            )
            pillView.frame = pillFrame
            titleLabel.frame = pillFrame.insetBy(dx: 4, dy: 0)
        }

        func configure(text: String, isPrimary: Bool, isDark: Bool, font: UIFont) {
            titleLabel.text = text
            titleLabel.font = font
            let normalTextColor: UIColor = isDark ? .white : .label
            titleLabel.textColor = isPrimary ? .systemBlue : normalTextColor
            normalBgColor = isPrimary
                ? UIColor.systemBlue.withAlphaComponent(isDark ? 0.30 : 0.14)
                : .clear
            pressedBgColor = isPrimary
                ? UIColor.systemBlue.withAlphaComponent(isDark ? 0.46 : 0.24)
                : (isDark ? UIColor.white.withAlphaComponent(0.16) : UIColor.black.withAlphaComponent(0.08))
            pillView.backgroundColor = isHighlighted ? pressedBgColor : normalBgColor
        }
    }

    /// Full-bleed Apple-native right-corner chevron toggle button (`52 x 48 pt`, zero edge dead
    /// zones, subtle press feedback, chevron optically aligned with the candidate strip baseline).
    private final class ExpandToggleButton: UIButton {
        private let iconView = UIImageView()
        private let pressBackdrop = UIView()

        var pressedBgColor: UIColor = UIColor.label.withAlphaComponent(0.10) {
            didSet { updateHighlight() }
        }

        var iconTintColor: UIColor = .label {
            didSet { iconView.tintColor = iconTintColor }
        }

        var iconImage: UIImage? {
            get { iconView.image }
            set { iconView.image = newValue }
        }

        override var isHighlighted: Bool {
            didSet { updateHighlight() }
        }

        override init(frame: CGRect) {
            super.init(frame: frame)
            pressBackdrop.layer.cornerRadius = 8
            pressBackdrop.isUserInteractionEnabled = false
            pressBackdrop.backgroundColor = .clear
            addSubview(pressBackdrop)

            iconView.contentMode = .center
            iconView.isUserInteractionEnabled = false
            addSubview(iconView)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) {
            fatalError("init(coder:) is not supported")
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            pressBackdrop.frame = bounds.insetBy(dx: 5, dy: 5)
            // Optically center slightly below vertical midpoint (+2 pt) to align with candidates.
            iconView.frame = CGRect(x: 0, y: 2, width: bounds.width, height: max(0, bounds.height - 2))
        }

        override func point(inside point: CGPoint, with event: UIEvent?) -> Bool {
            bounds.insetBy(dx: -4, dy: -4).contains(point)
        }

        private func updateHighlight() {
            pressBackdrop.backgroundColor = isHighlighted ? pressedBgColor : .clear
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
            bounds.insetBy(dx: -3, dy: -8).contains(point)
        }
    }

    private let separatorLine = UIView()
    private let preeditLabel = UILabel()
    private let expandedPreeditLabel = UILabel()
    private let stripLayout = HorizontalCandidateStripLayout()
    private lazy var candidateCollectionView = UICollectionView(frame: .zero, collectionViewLayout: stripLayout)
    private let composingGhostChip = UIButton(type: .system)
    private var ghostZeroWidthConstraint: NSLayoutConstraint?
    private let expandDivider = UIView()
    private let expandButton = ExpandToggleButton(type: .custom)
    private var expandWidthConstraint: NSLayoutConstraint?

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
    private let dismissButton = UIButton(type: .system)

    private let impactGenerator = UIImpactFeedbackGenerator(style: .light)

    private var currentCandidates: [IndexedCandidate] = []
    private var loadedRawCount: Int = 0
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
        withConfiguration: UIImage.SymbolConfiguration(pointSize: 16, weight: .semibold)
    )
    private let chevronUpImage = UIImage(
        systemName: "chevron.up",
        withConfiguration: UIImage.SymbolConfiguration(pointSize: 16, weight: .semibold)
    )
    private let regularCandidateFont = UIFont.systemFont(ofSize: 20, weight: .regular)
    private let primaryCandidateFont = UIFont.systemFont(ofSize: 20, weight: .semibold)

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
        // Full-bleed corner forgiveness: whenever the expand/collapse chevron is visible, any touch
        // anywhere in the rightmost corner strip (including divider & screen bezel) routes straight
        // to `expandButton` so it can never be missed or swallowed by a clipped edge candidate.
        if !expandButton.isHidden,
           expandButton.bounds.width > 1,
           point.x >= expandButton.frame.minX - 4
        {
            return expandButton
        }
        // When showing post-commit quick punctuation, redirect vertical margin taps straight into
        // `postCommitStack` so top/bottom edges of the bar never drop taps.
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

        stripLayout.regularFont = regularCandidateFont
        stripLayout.primaryFont = primaryCandidateFont

        candidateCollectionView.translatesAutoresizingMaskIntoConstraints = false
        candidateCollectionView.backgroundColor = .clear
        candidateCollectionView.showsHorizontalScrollIndicator = false
        candidateCollectionView.showsVerticalScrollIndicator = false
        candidateCollectionView.alwaysBounceHorizontal = true
        candidateCollectionView.alwaysBounceVertical = false
        candidateCollectionView.isDirectionalLockEnabled = true
        candidateCollectionView.bounces = true
        candidateCollectionView.delaysContentTouches = true
        candidateCollectionView.canCancelContentTouches = true
        candidateCollectionView.contentInsetAdjustmentBehavior = .never
        candidateCollectionView.clipsToBounds = true
        if #available(iOS 26.0, *) {
            candidateCollectionView.topEdgeEffect.isHidden = true
            candidateCollectionView.bottomEdgeEffect.isHidden = true
            candidateCollectionView.leftEdgeEffect.isHidden = true
            candidateCollectionView.rightEdgeEffect.isHidden = true
        }
        candidateCollectionView.dataSource = self
        candidateCollectionView.delegate = self
        candidateCollectionView.register(
            HorizontalCandidateCell.self,
            forCellWithReuseIdentifier: HorizontalCandidateCell.reuseID
        )
        candidateCollectionView.isHidden = true
        addSubview(candidateCollectionView)

        // Floating inline pinyin preedit sits visually above the candidate text baseline while
        // remaining non-interactive so the entire 48 pt bar height natively drives collectionView.
        preeditLabel.translatesAutoresizingMaskIntoConstraints = false
        preeditLabel.font = .monospacedSystemFont(ofSize: 11.5, weight: .medium)
        preeditLabel.lineBreakMode = .byTruncatingHead
        preeditLabel.isUserInteractionEnabled = false
        preeditLabel.setContentHuggingPriority(.init(200), for: .horizontal)
        preeditLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        preeditLabel.isHidden = true
        addSubview(preeditLabel)

        // Clean full-height pinyin header displayed while the vertical candidate grid is expanded
        // (mirrors Apple iOS Pinyin so tapping `⌃` never mis-taps a top-bar candidate).
        expandedPreeditLabel.translatesAutoresizingMaskIntoConstraints = false
        expandedPreeditLabel.font = .systemFont(ofSize: 16, weight: .medium)
        expandedPreeditLabel.lineBreakMode = .byTruncatingHead
        expandedPreeditLabel.isUserInteractionEnabled = false
        expandedPreeditLabel.isHidden = true
        addSubview(expandedPreeditLabel)

        var composingGhostCfg = UIButton.Configuration.plain()
        composingGhostCfg.contentInsets = NSDirectionalEdgeInsets(top: 4, leading: 8, bottom: 4, trailing: 8)
        composingGhostCfg.titleLineBreakMode = .byTruncatingTail
        composingGhostChip.translatesAutoresizingMaskIntoConstraints = false
        composingGhostChip.configuration = composingGhostCfg
        composingGhostChip.titleLabel?.font = .systemFont(ofSize: 13, weight: .medium)
        composingGhostChip.layer.cornerRadius = 9
        composingGhostChip.setContentHuggingPriority(.required, for: .horizontal)
        composingGhostChip.setContentCompressionResistancePriority(.defaultHigh, for: .horizontal)
        composingGhostChip.isHidden = true
        composingGhostChip.addTarget(self, action: #selector(handleGhostTap), for: .touchUpInside)
        addSubview(composingGhostChip)

        expandDivider.translatesAutoresizingMaskIntoConstraints = false
        expandDivider.isUserInteractionEnabled = false
        expandDivider.isHidden = true
        addSubview(expandDivider)

        expandButton.translatesAutoresizingMaskIntoConstraints = false
        expandButton.iconImage = chevronDownImage
        expandButton.accessibilityLabel = "展开更多候选"
        expandButton.isHidden = true
        expandButton.addTarget(self, action: #selector(handleExpandTap), for: .touchUpInside)
        addSubview(expandButton)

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

        let expandWidth = expandButton.widthAnchor.constraint(equalToConstant: 0)
        expandWidthConstraint = expandWidth

        let ghostZeroWidth = composingGhostChip.widthAnchor.constraint(equalToConstant: 0)
        ghostZeroWidth.isActive = true
        ghostZeroWidthConstraint = ghostZeroWidth

        NSLayoutConstraint.activate([
            separatorLine.topAnchor.constraint(equalTo: topAnchor),
            separatorLine.leadingAnchor.constraint(equalTo: leadingAnchor),
            separatorLine.trailingAnchor.constraint(equalTo: trailingAnchor),
            separatorLine.heightAnchor.constraint(equalToConstant: 0.5),

            // Full-bleed 52 x 48 pt right-edge expand/collapse button (0 pt dead margins).
            expandButton.topAnchor.constraint(equalTo: topAnchor),
            expandButton.bottomAnchor.constraint(equalTo: bottomAnchor),
            expandButton.trailingAnchor.constraint(equalTo: trailingAnchor),
            expandWidth,

            expandDivider.trailingAnchor.constraint(equalTo: expandButton.leadingAnchor),
            expandDivider.centerYAnchor.constraint(equalTo: centerYAnchor, constant: 2),
            expandDivider.widthAnchor.constraint(equalToConstant: 0.5),
            expandDivider.heightAnchor.constraint(equalToConstant: 24),

            composingGhostChip.trailingAnchor.constraint(equalTo: expandDivider.leadingAnchor, constant: -2),
            composingGhostChip.centerYAnchor.constraint(equalTo: centerYAnchor, constant: 2),
            composingGhostChip.widthAnchor.constraint(lessThanOrEqualToConstant: 144),

            // Horizontal candidate collectionView spans the ENTIRE 48 pt height right up to the
            // divider so every pixel is swipeable/tappable with zero coordinate mapping bugs.
            candidateCollectionView.topAnchor.constraint(equalTo: topAnchor),
            candidateCollectionView.bottomAnchor.constraint(equalTo: bottomAnchor),
            candidateCollectionView.leadingAnchor.constraint(equalTo: leadingAnchor),
            candidateCollectionView.trailingAnchor.constraint(equalTo: composingGhostChip.leadingAnchor),

            preeditLabel.topAnchor.constraint(equalTo: topAnchor, constant: 1),
            preeditLabel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 10),
            preeditLabel.trailingAnchor.constraint(equalTo: composingGhostChip.leadingAnchor, constant: -6),
            preeditLabel.heightAnchor.constraint(equalToConstant: 12),

            expandedPreeditLabel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12),
            expandedPreeditLabel.trailingAnchor.constraint(equalTo: expandDivider.leadingAnchor, constant: -8),
            expandedPreeditLabel.centerYAnchor.constraint(equalTo: centerYAnchor),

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
        self.loadedRawCount = sourceCandidates.count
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
        }

        // Show the right-edge expand chevron consistently whenever composing has > 1 candidate
        // (matching Apple native Pinyin muscle memory).
        let shouldHideExpand = !isComposing || (effectiveTotal <= 1 && !isGridExpanded)
        if expandButton.isHidden != shouldHideExpand {
            expandButton.isHidden = shouldHideExpand
        }
        if expandDivider.isHidden != shouldHideExpand {
            expandDivider.isHidden = shouldHideExpand
        }
        let targetExpandWidth: CGFloat = shouldHideExpand ? 0 : 52
        if expandWidthConstraint?.constant != targetExpandWidth {
            expandWidthConstraint?.constant = targetExpandWidth
        }
        if lastExpandedIconState != isGridExpanded {
            lastExpandedIconState = isGridExpanded
            expandButton.iconImage = isGridExpanded ? chevronUpImage : chevronDownImage
            expandButton.accessibilityLabel = isGridExpanded ? "收起候选网格" : "展开更多候选"
        }

        let showStrip = isComposing && !isGridExpanded
        let showExpandedHeader = isComposing && isGridExpanded
        if candidateCollectionView.isHidden != !showStrip {
            candidateCollectionView.isHidden = !showStrip
        }
        if preeditLabel.isHidden != !showStrip {
            preeditLabel.isHidden = !showStrip
        }
        if expandedPreeditLabel.isHidden != !showExpandedHeader {
            expandedPreeditLabel.isHidden = !showExpandedHeader
        }

        if !isComposing {
            if !composingGhostChip.isHidden {
                composingGhostChip.isHidden = true
                lastComposingGhostText = ""
            }
            if ghostZeroWidthConstraint?.isActive != true {
                ghostZeroWidthConstraint?.isActive = true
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
                if currentPostCommitPuncts != postCommitPunctuations {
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
            if !currentCandidates.isEmpty {
                currentCandidates = []
                stripLayout.texts = []
                candidateCollectionView.reloadData()
            }
            lastHighlightedIndex = -1
            lastPreeditText = ""
            return
        }

        if !hintLabel.isHidden {
            hintLabel.isHidden = true
        }
        let showComposingGhost = showStrip && !effectiveGhost.isEmpty
        if lastComposingGhostText != (showComposingGhost ? effectiveGhost : "") {
            lastComposingGhostText = showComposingGhost ? effectiveGhost : ""
            if showComposingGhost {
                composingGhostChip.setTitle("⇥ \(effectiveGhost)", for: .normal)
            }
        }
        if composingGhostChip.isHidden != !showComposingGhost {
            composingGhostChip.isHidden = !showComposingGhost
        }
        if ghostZeroWidthConstraint?.isActive != !showComposingGhost {
            ghostZeroWidthConstraint?.isActive = !showComposingGhost
        }

        let preeditChanged = lastPreeditText != response.preeditText
        if preeditChanged {
            lastPreeditText = response.preeditText
            preeditLabel.text = response.preeditText
            expandedPreeditLabel.text = response.preeditText
        }

        let candidatesChanged = currentCandidates != primaryCandidates || lastHighlightedIndex != response.highlightedIndex
        if candidatesChanged {
            let isPureAppend = !preeditChanged
                && !currentCandidates.isEmpty
                && primaryCandidates.count > currentCandidates.count
                && lastHighlightedIndex == response.highlightedIndex
                && zip(currentCandidates, primaryCandidates).allSatisfy { $0 == $1 }

            let prevCount = currentCandidates.count
            currentCandidates = primaryCandidates
            lastHighlightedIndex = response.highlightedIndex

            let highlightedPos = primaryCandidates.firstIndex(where: { $0.engineIndex == response.highlightedIndex }) ?? -1
            stripLayout.highlightedPosition = highlightedPos
            stripLayout.texts = primaryCandidates.map { $0.candidate.text }

            if isPureAppend && candidateCollectionView.numberOfItems(inSection: 0) == prevCount {
                let newPaths = (prevCount..<primaryCandidates.count).map { IndexPath(item: $0, section: 0) }
                UIView.performWithoutAnimation {
                    candidateCollectionView.insertItems(at: newPaths)
                }
            } else {
                candidateCollectionView.reloadData()
                if candidateCollectionView.contentOffset != .zero {
                    candidateCollectionView.setContentOffset(.zero, animated: false)
                }
            }
        }
    }

    // MARK: - Horizontal Candidate UICollectionViewDataSource / Delegate

    func collectionView(_ collectionView: UICollectionView, numberOfItemsInSection section: Int) -> Int {
        currentCandidates.count
    }

    func collectionView(
        _ collectionView: UICollectionView,
        cellForItemAt indexPath: IndexPath
    ) -> UICollectionViewCell {
        guard let cell = collectionView.dequeueReusableCell(
            withReuseIdentifier: HorizontalCandidateCell.reuseID,
            for: indexPath
        ) as? HorizontalCandidateCell else {
            return UICollectionViewCell()
        }
        let item = currentCandidates[indexPath.item]
        let isPrimary = item.engineIndex == lastHighlightedIndex
        let isDark = traitCollection.userInterfaceStyle == .dark
        cell.configure(
            text: item.candidate.text,
            isPrimary: isPrimary,
            isDark: isDark,
            font: isPrimary ? primaryCandidateFont : regularCandidateFont
        )
        return cell
    }

    func collectionView(_ collectionView: UICollectionView, didSelectItemAt indexPath: IndexPath) {
        collectionView.deselectItem(at: indexPath, animated: false)
        guard indexPath.item >= 0, indexPath.item < currentCandidates.count else { return }
        fireTapFeedback()
        onSelectCandidate?(currentCandidates[indexPath.item].engineIndex)
    }

    func scrollViewWillBeginDragging(_ scrollView: UIScrollView) {
        guard scrollView === candidateCollectionView,
              !isGridExpanded,
              !isRequestingMoreCandidates,
              loadedRawCount < totalCandidateCount
        else { return }
        // Eagerly extend the strip the instant the user starts dragging (before flick release)
        // so UIKit deceleration inertia sees the full contentWidth with zero invisible walls.
        isRequestingMoreCandidates = true
        onRequestMoreCandidates?()
    }

    func scrollViewDidScroll(_ scrollView: UIScrollView) {
        guard scrollView === candidateCollectionView,
              !candidateCollectionView.isHidden,
              !isGridExpanded,
              !isRequestingMoreCandidates,
              loadedRawCount < totalCandidateCount
        else { return }
        let contentWidth = scrollView.contentSize.width
        let visibleWidth = scrollView.bounds.width
        guard contentWidth > 0, visibleWidth > 0 else { return }
        if scrollView.contentOffset.x + visibleWidth >= contentWidth - 500 {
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
        // `UICollectionView` already reuses O(1) visible cells; nothing extra to release.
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
        expandedPreeditLabel.textColor = fg
        schemeBadge.textColor = isDark ? UIColor.lightGray : UIColor.secondaryLabel
        hintLabel.textColor = .systemOrange
        expandDivider.backgroundColor = isDark
            ? UIColor.white.withAlphaComponent(0.16)
            : UIColor.black.withAlphaComponent(0.14)
        expandButton.iconTintColor = fg
        expandButton.pressedBgColor = isDark
            ? UIColor.white.withAlphaComponent(0.16)
            : UIColor.black.withAlphaComponent(0.09)
        dismissButton.tintColor = fg
        if !currentCandidates.isEmpty {
            candidateCollectionView.reloadData()
        }
    }

    private func fireTapFeedback() {
        UIDevice.current.playInputClick()
        if hapticsEnabled {
            impactGenerator.impactOccurred(intensity: 0.34)
            impactGenerator.prepare()
        }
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
    private var loadedRawCount: Int = 0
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
        collectionView.delaysContentTouches = true
        collectionView.canCancelContentTouches = true
        collectionView.contentInsetAdjustmentBehavior = .never
        collectionView.contentInset = UIEdgeInsets(top: 0, left: 0, bottom: 12, right: 0)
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
        loadedRawCount = candidates.count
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

        if isPureAppend && collectionView.numberOfItems(inSection: 0) == prevCount {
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
              loadedRawCount < totalCandidateCount
        else { return }
        let contentHeight = scrollView.contentSize.height
        let visibleHeight = scrollView.bounds.height
        guard contentHeight > 0, visibleHeight > 0 else { return }
        if scrollView.contentOffset.y + visibleHeight >= contentHeight - 300 {
            isRequestingMore = true
            onRequestMoreCandidates?()
        }
    }
}
