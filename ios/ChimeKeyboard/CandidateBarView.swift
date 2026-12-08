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
    var onLongPressCandidate: ((_ engineIndex: Int, _ text: String) -> Void)?
    var onConfirmDemoteCandidate: ((Int) -> Void)?
    var onRequestMoreCandidates: (() -> Void)?
    var onAcceptGhost: (() -> Void)?
    var onInsertQuickPunctuation: ((String) -> Void)?
    var onUndoDelete: (() -> Void)?
    var onPasteClipboard: (() -> Void)?
    var onToggleEmojiPicker: (() -> Void)?
    var onEditPreeditRaw: ((String) -> Void)?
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
    // Interactive syllable strip shown in the top bar while the candidate grid is expanded
    // (tap any syllable to truncate/re-edit; tap `'` to insert a syllable split like `xi'an`).
    private let expandedPreeditScrollView = UIScrollView()
    private let expandedSyllableStack = UIStackView()
    private var expandedSyllableTokens: [String] = []
    private let stripLayout = HorizontalCandidateStripLayout()
    private lazy var candidateCollectionView = UICollectionView(frame: .zero, collectionViewLayout: stripLayout)
    private let composingGhostChip = UIButton(type: .system)
    private var ghostZeroWidthConstraint: NSLayoutConstraint?
    private let expandDivider = UIView()
    private let expandButton = ExpandToggleButton(type: .custom)
    private var expandWidthConstraint: NSLayoutConstraint?

    // Inline long-press candidate action overlay (`「词」 [降低/删词] [取消]`)
    private let demoteConfirmBar = UIView()
    private let demoteTitleLabel = UILabel()
    private let demoteActionButton = UIButton(type: .system)
    private let demoteCancelButton = UIButton(type: .system)
    private var pendingDemoteEngineIndex: Int?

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
    private let undoButton = UIButton(type: .system)
    private let clipboardButton = UIButton(type: .system)
    private let ghostButton = UIButton(type: .system)
    private let hintLabel = UILabel()
    private let emojiButton = UIButton(type: .system)
    private let micButton = UIButton(type: .system)
    private let dismissButton = UIButton(type: .system)
    private var isEmojiPickerVisible: Bool = false
    private var undoAvailable: Bool = false
    private var clipboardHintTitle: String?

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
        if !demoteConfirmBar.isHidden {
            let mapped = convert(point, to: demoteConfirmBar)
            return demoteConfirmBar.hitTest(mapped, with: event) ?? demoteConfirmBar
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
        let stripLongPress = UILongPressGestureRecognizer(target: self, action: #selector(handleStripLongPress(_:)))
        stripLongPress.minimumPressDuration = 0.45
        candidateCollectionView.addGestureRecognizer(stripLongPress)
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

        // Interactive syllable pills shown while the vertical candidate grid is expanded
        // (tap any syllable to truncate/re-edit; tap `'` to insert a syllable separator).
        expandedPreeditScrollView.translatesAutoresizingMaskIntoConstraints = false
        expandedPreeditScrollView.showsHorizontalScrollIndicator = false
        expandedPreeditScrollView.showsVerticalScrollIndicator = false
        expandedPreeditScrollView.alwaysBounceHorizontal = false
        expandedPreeditScrollView.isHidden = true
        addSubview(expandedPreeditScrollView)

        expandedSyllableStack.translatesAutoresizingMaskIntoConstraints = false
        expandedSyllableStack.axis = .horizontal
        expandedSyllableStack.alignment = .center
        expandedSyllableStack.spacing = 4
        expandedPreeditScrollView.addSubview(expandedSyllableStack)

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

        var undoCfg = UIButton.Configuration.plain()
        undoCfg.contentInsets = NSDirectionalEdgeInsets(top: 4, leading: 10, bottom: 4, trailing: 10)
        undoCfg.title = "↩ 撤销删除"
        undoCfg.titleTextAttributesTransformer = UIConfigurationTextAttributesTransformer { incoming in
            var out = incoming
            out.font = .systemFont(ofSize: 13, weight: .semibold)
            return out
        }
        undoButton.configuration = undoCfg
        undoButton.layer.cornerRadius = 12
        undoButton.isHidden = true
        undoButton.addTarget(self, action: #selector(handleUndoTap), for: .touchUpInside)

        var clipCfg = UIButton.Configuration.plain()
        clipCfg.contentInsets = NSDirectionalEdgeInsets(top: 4, leading: 10, bottom: 4, trailing: 10)
        clipCfg.image = UIImage(
            systemName: "doc.on.clipboard",
            withConfiguration: UIImage.SymbolConfiguration(pointSize: 12.5, weight: .semibold)
        )
        clipCfg.imagePadding = 4
        clipCfg.titleLineBreakMode = .byTruncatingTail
        clipCfg.titleTextAttributesTransformer = UIConfigurationTextAttributesTransformer { incoming in
            var out = incoming
            out.font = .systemFont(ofSize: 13, weight: .medium)
            return out
        }
        clipboardButton.configuration = clipCfg
        clipboardButton.layer.cornerRadius = 12
        clipboardButton.isHidden = true
        clipboardButton.addTarget(self, action: #selector(handleClipboardTap), for: .touchUpInside)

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

        let emojiCfg = UIImage.SymbolConfiguration(pointSize: 16, weight: .medium)
        emojiButton.setImage(UIImage(systemName: "face.smiling", withConfiguration: emojiCfg), for: .normal)
        emojiButton.layer.cornerRadius = 14
        emojiButton.accessibilityLabel = "Emoji 表情面板"
        emojiButton.addTarget(self, action: #selector(handleEmojiTap), for: .touchUpInside)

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

        // Minimalist native idle strip: contextual undo / clipboard / hint / ghost + Emoji + Voice.
        toolbarStack.addArrangedSubview(undoButton)
        toolbarStack.addArrangedSubview(clipboardButton)
        toolbarStack.addArrangedSubview(hintLabel)
        toolbarStack.addArrangedSubview(ghostButton)
        toolbarStack.addArrangedSubview(spacer)
        toolbarStack.addArrangedSubview(emojiButton)
        toolbarStack.addArrangedSubview(micButton)

        // Inline candidate long-press confirmation bar (pure UIKit, zero UIAlertController).
        demoteConfirmBar.translatesAutoresizingMaskIntoConstraints = false
        demoteConfirmBar.isHidden = true
        addSubview(demoteConfirmBar)

        demoteTitleLabel.translatesAutoresizingMaskIntoConstraints = false
        demoteTitleLabel.font = .systemFont(ofSize: 15, weight: .semibold)
        demoteTitleLabel.lineBreakMode = .byTruncatingTail
        demoteConfirmBar.addSubview(demoteTitleLabel)

        var demoteBtnCfg = UIButton.Configuration.plain()
        demoteBtnCfg.title = "降低 / 删词"
        demoteBtnCfg.contentInsets = NSDirectionalEdgeInsets(top: 5, leading: 12, bottom: 5, trailing: 12)
        demoteBtnCfg.titleTextAttributesTransformer = UIConfigurationTextAttributesTransformer { incoming in
            var out = incoming
            out.font = .systemFont(ofSize: 13.5, weight: .semibold)
            return out
        }
        demoteActionButton.translatesAutoresizingMaskIntoConstraints = false
        demoteActionButton.configuration = demoteBtnCfg
        demoteActionButton.layer.cornerRadius = 10
        demoteActionButton.addTarget(self, action: #selector(handleConfirmDemoteTap), for: .touchUpInside)
        demoteConfirmBar.addSubview(demoteActionButton)

        var cancelBtnCfg = UIButton.Configuration.plain()
        cancelBtnCfg.title = "取消"
        cancelBtnCfg.contentInsets = NSDirectionalEdgeInsets(top: 5, leading: 10, bottom: 5, trailing: 10)
        cancelBtnCfg.titleTextAttributesTransformer = UIConfigurationTextAttributesTransformer { incoming in
            var out = incoming
            out.font = .systemFont(ofSize: 13.5, weight: .medium)
            return out
        }
        demoteCancelButton.translatesAutoresizingMaskIntoConstraints = false
        demoteCancelButton.configuration = cancelBtnCfg
        demoteCancelButton.layer.cornerRadius = 10
        demoteCancelButton.addTarget(self, action: #selector(handleCancelDemoteTap), for: .touchUpInside)
        demoteConfirmBar.addSubview(demoteCancelButton)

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

            expandedPreeditScrollView.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            expandedPreeditScrollView.trailingAnchor.constraint(equalTo: expandDivider.leadingAnchor, constant: -6),
            expandedPreeditScrollView.topAnchor.constraint(equalTo: topAnchor, constant: 4),
            expandedPreeditScrollView.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),

            expandedSyllableStack.topAnchor.constraint(equalTo: expandedPreeditScrollView.contentLayoutGuide.topAnchor),
            expandedSyllableStack.bottomAnchor.constraint(equalTo: expandedPreeditScrollView.contentLayoutGuide.bottomAnchor),
            expandedSyllableStack.leadingAnchor.constraint(equalTo: expandedPreeditScrollView.contentLayoutGuide.leadingAnchor),
            expandedSyllableStack.trailingAnchor.constraint(equalTo: expandedPreeditScrollView.contentLayoutGuide.trailingAnchor),
            expandedSyllableStack.heightAnchor.constraint(equalTo: expandedPreeditScrollView.frameLayoutGuide.heightAnchor),

            demoteConfirmBar.topAnchor.constraint(equalTo: topAnchor),
            demoteConfirmBar.bottomAnchor.constraint(equalTo: bottomAnchor),
            demoteConfirmBar.leadingAnchor.constraint(equalTo: leadingAnchor),
            demoteConfirmBar.trailingAnchor.constraint(equalTo: trailingAnchor),

            demoteTitleLabel.leadingAnchor.constraint(equalTo: demoteConfirmBar.leadingAnchor, constant: 12),
            demoteTitleLabel.centerYAnchor.constraint(equalTo: demoteConfirmBar.centerYAnchor),
            demoteTitleLabel.trailingAnchor.constraint(lessThanOrEqualTo: demoteActionButton.leadingAnchor, constant: -8),

            demoteCancelButton.trailingAnchor.constraint(equalTo: demoteConfirmBar.trailingAnchor, constant: -8),
            demoteCancelButton.centerYAnchor.constraint(equalTo: demoteConfirmBar.centerYAnchor),
            demoteActionButton.trailingAnchor.constraint(equalTo: demoteCancelButton.leadingAnchor, constant: -6),
            demoteActionButton.centerYAnchor.constraint(equalTo: demoteConfirmBar.centerYAnchor),

            toolbarStack.topAnchor.constraint(equalTo: topAnchor, constant: 4),
            toolbarStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),
            toolbarStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 10),
            toolbarStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -10),

            postCommitStack.topAnchor.constraint(equalTo: topAnchor, constant: 4),
            postCommitStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),
            postCommitStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 6),
            postCommitStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -6),

            clipboardButton.widthAnchor.constraint(lessThanOrEqualToConstant: 168),
            ghostButton.widthAnchor.constraint(lessThanOrEqualToConstant: 180),
            postCommitGhostButton.widthAnchor.constraint(lessThanOrEqualToConstant: 112),
            emojiButton.widthAnchor.constraint(equalToConstant: 36),
            emojiButton.heightAnchor.constraint(equalToConstant: 32),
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
        postCommitPunctuations: [String] = [],
        isEmojiPickerVisible: Bool = false,
        undoAvailable: Bool = false,
        clipboardHintTitle: String? = nil
    ) {
        self.isSecureEntry = isSecureEntry
        self.voiceEnabled = settings.voiceEnabled
        self.isGridExpanded = isGridExpanded
        self.isEmojiPickerVisible = isEmojiPickerVisible
        self.undoAvailable = undoAvailable
        self.clipboardHintTitle = clipboardHintTitle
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
        if !isComposing && !demoteConfirmBar.isHidden {
            dismissDemoteConfirmation()
        }
        let showUndoOrClip = undoAvailable || (clipboardHintTitle != nil && !isSecureEntry)
        let showPostCommit = !isComposing
            && !isSecureEntry
            && !isEmojiPickerVisible
            && !showUndoOrClip
            && !postCommitPunctuations.isEmpty
            && hintLabel.isHidden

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
        if expandedPreeditScrollView.isHidden != !showExpandedHeader {
            expandedPreeditScrollView.isHidden = !showExpandedHeader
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
            if emojiButton.isHidden != isSecureEntry {
                emojiButton.isHidden = isSecureEntry
            }
            let voiceReady = hasFullAccess && settings.voiceEnabled
            let isDark = traitCollection.userInterfaceStyle == .dark
            let readyBg = UIColor.systemBlue.withAlphaComponent(isDark ? 0.28 : 0.12)
            let mutedBg = isDark ? UIColor.white.withAlphaComponent(0.10) : UIColor.black.withAlphaComponent(0.06)
            for btn in [micButton, postCommitMicButton] {
                btn.tintColor = voiceReady ? .systemBlue : .secondaryLabel
                btn.backgroundColor = voiceReady ? readyBg : mutedBg
            }
            emojiButton.tintColor = isEmojiPickerVisible ? .systemBlue : (isDark ? .white : .label)
            emojiButton.backgroundColor = isEmojiPickerVisible ? readyBg : mutedBg

            // Priority left-side idle pills: Undo > Clipboard > Hint > Ghost
            let showUndo = undoAvailable && !isSecureEntry
            if undoButton.isHidden != !showUndo {
                undoButton.isHidden = !showUndo
            }
            let showClip = !showUndo && !isSecureEntry && (clipboardHintTitle != nil)
            if clipboardButton.isHidden != !showClip {
                clipboardButton.isHidden = !showClip
            }
            if let title = clipboardHintTitle, showClip {
                var cfg = clipboardButton.configuration ?? UIButton.Configuration.plain()
                if cfg.title != title {
                    cfg.title = title
                    clipboardButton.configuration = cfg
                }
            }
            if lastGhostText != effectiveGhost || showUndo || showClip {
                lastGhostText = effectiveGhost
                if !effectiveGhost.isEmpty && !showUndo && !showClip {
                    let chipTitle = "⇥ \(effectiveGhost)"
                    ghostButton.setTitle(chipTitle, for: .normal)
                    ghostButton.isHidden = false
                    postCommitGhostButton.setTitle(chipTitle, for: .normal)
                    postCommitGhostButton.isHidden = false
                } else {
                    ghostButton.isHidden = true
                    postCommitGhostButton.isHidden = effectiveGhost.isEmpty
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
        }
        if showExpandedHeader {
            rebuildExpandedSyllableChips(preedit: response.preeditText)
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
        schemeBadge.textColor = isDark ? UIColor.lightGray : UIColor.secondaryLabel
        hintLabel.textColor = .systemOrange
        undoButton.backgroundColor = UIColor.systemOrange.withAlphaComponent(isDark ? 0.30 : 0.16)
        undoButton.tintColor = .systemOrange
        clipboardButton.backgroundColor = ghostBg
        clipboardButton.tintColor = .systemBlue
        demoteConfirmBar.backgroundColor = isDark
            ? UIColor(white: 0.16, alpha: 0.98)
            : UIColor(red: 0.92, green: 0.93, blue: 0.96, alpha: 0.98)
        demoteTitleLabel.textColor = fg
        demoteActionButton.backgroundColor = UIColor.systemRed.withAlphaComponent(isDark ? 0.32 : 0.14)
        demoteActionButton.tintColor = .systemRed
        demoteCancelButton.backgroundColor = secondaryPunctBg
        demoteCancelButton.tintColor = fg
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
        if isGridExpanded && !lastPreeditText.isEmpty {
            expandedSyllableTokens = []
            rebuildExpandedSyllableChips(preedit: lastPreeditText)
        }
    }

    func showDemoteConfirmation(engineIndex: Int, text: String) {
        pendingDemoteEngineIndex = engineIndex
        demoteTitleLabel.text = "「\(text)」"
        demoteConfirmBar.isHidden = false
        bringSubviewToFront(demoteConfirmBar)
    }

    func dismissDemoteConfirmation() {
        pendingDemoteEngineIndex = nil
        demoteConfirmBar.isHidden = true
    }

    private func rebuildExpandedSyllableChips(preedit: String) {
        let tokens = preedit
            .split(whereSeparator: { $0 == " " || $0 == "'" })
            .map(String.init)
            .filter { !$0.isEmpty }
        guard tokens != expandedSyllableTokens else { return }
        expandedSyllableTokens = tokens
        for view in expandedSyllableStack.arrangedSubviews {
            expandedSyllableStack.removeArrangedSubview(view)
            view.removeFromSuperview()
        }
        let isDark = traitCollection.userInterfaceStyle == .dark
        let chipBg = isDark ? UIColor.white.withAlphaComponent(0.14) : UIColor.white.withAlphaComponent(0.85)
        let fg: UIColor = isDark ? .white : .label
        for (idx, token) in tokens.enumerated() {
            let btn = UIButton(type: .system)
            btn.tag = idx
            var cfg = UIButton.Configuration.plain()
            cfg.title = token
            cfg.contentInsets = NSDirectionalEdgeInsets(top: 4, leading: 8, bottom: 4, trailing: 8)
            cfg.titleTextAttributesTransformer = UIConfigurationTextAttributesTransformer { incoming in
                var out = incoming
                out.font = .systemFont(ofSize: 14.5, weight: .medium)
                return out
            }
            btn.configuration = cfg
            btn.tintColor = fg
            btn.backgroundColor = chipBg
            btn.layer.cornerRadius = 8
            btn.addTarget(self, action: #selector(handleSyllableChipTap(_:)), for: .touchUpInside)
            expandedSyllableStack.addArrangedSubview(btn)
        }
        // Quick `'` syllable separator chip when composing ASCII pinyin (e.g. `xian` -> `xi'an`).
        let asciiTokens = tokens.filter { tok in tok.allSatisfy { $0.isASCII } }
        if !asciiTokens.isEmpty {
            let splitBtn = UIButton(type: .system)
            var cfg = UIButton.Configuration.plain()
            cfg.title = "分词 '"
            cfg.contentInsets = NSDirectionalEdgeInsets(top: 4, leading: 8, bottom: 4, trailing: 8)
            cfg.titleTextAttributesTransformer = UIConfigurationTextAttributesTransformer { incoming in
                var out = incoming
                out.font = .systemFont(ofSize: 13, weight: .semibold)
                return out
            }
            splitBtn.configuration = cfg
            splitBtn.tintColor = .systemBlue
            splitBtn.backgroundColor = UIColor.systemBlue.withAlphaComponent(isDark ? 0.28 : 0.14)
            splitBtn.layer.cornerRadius = 8
            splitBtn.addTarget(self, action: #selector(handleInsertApostropheTap), for: .touchUpInside)
            expandedSyllableStack.addArrangedSubview(splitBtn)
        }
    }

    @objc private func handleStripLongPress(_ recognizer: UILongPressGestureRecognizer) {
        guard recognizer.state == .began else { return }
        let pt = recognizer.location(in: candidateCollectionView)
        guard let indexPath = candidateCollectionView.indexPathForItem(at: pt),
              indexPath.item >= 0,
              indexPath.item < currentCandidates.count
        else { return }
        let item = currentCandidates[indexPath.item]
        fireTapFeedback()
        showDemoteConfirmation(engineIndex: item.engineIndex, text: item.candidate.text)
        onLongPressCandidate?(item.engineIndex, item.candidate.text)
    }

    @objc private func handleSyllableChipTap(_ sender: UIButton) {
        let idx = sender.tag
        guard idx >= 0, idx < expandedSyllableTokens.count else { return }
        let asciiPrefix = expandedSyllableTokens.prefix(idx + 1).filter { tok in tok.allSatisfy { $0.isASCII } }
        guard !asciiPrefix.isEmpty else { return }
        fireTapFeedback()
        onEditPreeditRaw?(asciiPrefix.joined(separator: "'"))
    }

    @objc private func handleInsertApostropheTap() {
        let asciiTokens = expandedSyllableTokens.filter { tok in tok.allSatisfy { $0.isASCII } }
        guard !asciiTokens.isEmpty else { return }
        fireTapFeedback()
        let raw = asciiTokens.joined()
        if raw.count >= 2 && !raw.contains("'") {
            // Split before the trailing vowel cluster (e.g. `xian` -> `xi'an`, `fangan` -> `fang'an`).
            let splitPos = max(1, raw.count - 2)
            let idx = raw.index(raw.startIndex, offsetBy: splitPos)
            onEditPreeditRaw?("\(raw[..<idx])'\(raw[idx...])")
        } else {
            onEditPreeditRaw?(asciiTokens.joined(separator: "'") + "'")
        }
    }

    @objc private func handleConfirmDemoteTap() {
        guard let idx = pendingDemoteEngineIndex else {
            dismissDemoteConfirmation()
            return
        }
        fireTapFeedback()
        dismissDemoteConfirmation()
        onConfirmDemoteCandidate?(idx)
    }

    @objc private func handleCancelDemoteTap() {
        fireTapFeedback()
        dismissDemoteConfirmation()
    }

    @objc private func handleUndoTap() {
        fireTapFeedback()
        onUndoDelete?()
    }

    @objc private func handleClipboardTap() {
        fireTapFeedback()
        onPasteClipboard?()
    }

    @objc private func handleEmojiTap() {
        fireTapFeedback()
        onToggleEmojiPicker?()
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
    var onLongPressCandidate: ((_ engineIndex: Int, _ text: String) -> Void)?
    var onRequestMoreCandidates: (() -> Void)?

    private struct GridEntry: Equatable {
        let engineIndex: Int
        let text: String
        let toneMask: UInt8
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
    private let toneBar = UIStackView()
    private var toneButtons: [UIButton] = []
    private let toneDivider = UIView()
    private var toneBarHeightConstraint: NSLayoutConstraint?
    private let impactGenerator = UIImpactFeedbackGenerator(style: .light)

    private var allEntries: [GridEntry] = []
    private var entries: [GridEntry] = []
    /// Active Mandarin tone filter (`0` = all, `1..4` = tones 1..4).
    private var activeToneFilter: UInt8 = 0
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

        toneBar.translatesAutoresizingMaskIntoConstraints = false
        toneBar.axis = .horizontal
        toneBar.alignment = .center
        toneBar.distribution = .fillEqually
        toneBar.spacing = 6
        toneBar.isLayoutMarginsRelativeArrangement = true
        toneBar.layoutMargins = UIEdgeInsets(top: 4, left: 8, bottom: 4, right: 8)
        addSubview(toneBar)

        let toneTitles = ["全部", "一声", "二声", "三声", "四声"]
        for (idx, title) in toneTitles.enumerated() {
            let btn = UIButton(type: .system)
            btn.tag = idx
            btn.setTitle(title, for: .normal)
            btn.titleLabel?.font = .systemFont(ofSize: 13, weight: idx == 0 ? .semibold : .medium)
            btn.layer.cornerRadius = 8
            btn.addTarget(self, action: #selector(handleToneFilterTap(_:)), for: .touchUpInside)
            toneButtons.append(btn)
            toneBar.addArrangedSubview(btn)
        }

        toneDivider.translatesAutoresizingMaskIntoConstraints = false
        addSubview(toneDivider)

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
        let gridLongPress = UILongPressGestureRecognizer(target: self, action: #selector(handleGridLongPress(_:)))
        gridLongPress.minimumPressDuration = 0.45
        collectionView.addGestureRecognizer(gridLongPress)
        addSubview(collectionView)

        let toneHeight = toneBar.heightAnchor.constraint(equalToConstant: 34)
        toneBarHeightConstraint = toneHeight

        NSLayoutConstraint.activate([
            topDivider.topAnchor.constraint(equalTo: topAnchor),
            topDivider.leadingAnchor.constraint(equalTo: leadingAnchor),
            topDivider.trailingAnchor.constraint(equalTo: trailingAnchor),
            topDivider.heightAnchor.constraint(equalToConstant: 0.5),

            toneBar.topAnchor.constraint(equalTo: topDivider.bottomAnchor),
            toneBar.leadingAnchor.constraint(equalTo: leadingAnchor),
            toneBar.trailingAnchor.constraint(equalTo: trailingAnchor),
            toneHeight,

            toneDivider.topAnchor.constraint(equalTo: toneBar.bottomAnchor),
            toneDivider.leadingAnchor.constraint(equalTo: leadingAnchor),
            toneDivider.trailingAnchor.constraint(equalTo: trailingAnchor),
            toneDivider.heightAnchor.constraint(equalToConstant: 0.5),

            collectionView.topAnchor.constraint(equalTo: toneDivider.bottomAnchor),
            collectionView.leadingAnchor.constraint(equalTo: leadingAnchor),
            collectionView.trailingAnchor.constraint(equalTo: trailingAnchor),
            collectionView.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
    }

    func update(
        candidates: [ChimeCandidate],
        tones: [UInt8] = [],
        totalCandidates: Int,
        highlightedIndex: Int = 0,
        resetScroll: Bool
    ) {
        isRequestingMore = false
        highlightedEngineIndex = highlightedIndex
        loadedRawCount = candidates.count
        totalCandidateCount = max(totalCandidates, candidates.count)
        if resetScroll {
            activeToneFilter = 0
        }

        // PM-24 Bar Exactness: exclude any `Completion` items while keeping exact global indices.
        var parsed: [GridEntry] = []
        parsed.reserveCapacity(candidates.count)
        var anyTonePresent = false
        for (idx, candidate) in candidates.enumerated() {
            if candidate.kind.caseInsensitiveCompare("Completion") == .orderedSame {
                continue
            }
            let mask: UInt8 = idx < tones.count ? tones[idx] : 0
            if mask != 0 { anyTonePresent = true }
            parsed.append(GridEntry(engineIndex: idx, text: candidate.text, toneMask: mask))
        }

        allEntries = parsed
        let showToneBar = anyTonePresent && parsed.count >= 6
        toneBar.isHidden = !showToneBar
        toneDivider.isHidden = !showToneBar
        toneBarHeightConstraint?.constant = showToneBar ? 34 : 0
        if !showToneBar {
            activeToneFilter = 0
        }
        updateToneButtonStyles()
        applyActiveToneFilter(resetScroll: resetScroll)
    }

    private func applyActiveToneFilter(resetScroll: Bool) {
        let filtered: [GridEntry]
        if activeToneFilter == 0 {
            filtered = allEntries
        } else {
            let bit: UInt8 = 1 << (activeToneFilter - 1)
            filtered = allEntries.filter { ($0.toneMask & bit) != 0 }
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

    private func updateToneButtonStyles() {
        let isDark = traitCollection.userInterfaceStyle == .dark
        let activeBg = UIColor.systemBlue.withAlphaComponent(isDark ? 0.34 : 0.16)
        let normalBg = isDark ? UIColor.white.withAlphaComponent(0.08) : UIColor.black.withAlphaComponent(0.05)
        let fg: UIColor = isDark ? .white : .label
        for btn in toneButtons {
            let selected = UInt8(btn.tag) == activeToneFilter
            btn.backgroundColor = selected ? activeBg : normalBg
            btn.tintColor = selected ? .systemBlue : fg
            btn.titleLabel?.font = .systemFont(ofSize: 13, weight: selected ? .semibold : .medium)
        }
    }

    @objc private func handleToneFilterTap(_ sender: UIButton) {
        let chosen = UInt8(max(0, min(4, sender.tag)))
        UIDevice.current.playInputClick()
        if hapticsEnabled {
            impactGenerator.impactOccurred(intensity: 0.30)
            impactGenerator.prepare()
        }
        activeToneFilter = chosen
        updateToneButtonStyles()
        applyActiveToneFilter(resetScroll: true)
        if chosen != 0 && loadedRawCount < totalCandidateCount && !isRequestingMore {
            isRequestingMore = true
            onRequestMoreCandidates?()
        }
    }

    @objc private func handleGridLongPress(_ recognizer: UILongPressGestureRecognizer) {
        guard recognizer.state == .began else { return }
        let pt = recognizer.location(in: collectionView)
        guard let indexPath = collectionView.indexPathForItem(at: pt),
              indexPath.item >= 0,
              indexPath.item < entries.count
        else { return }
        let entry = entries[indexPath.item]
        UIDevice.current.playInputClick()
        if hapticsEnabled {
            impactGenerator.impactOccurred(intensity: 0.44)
            impactGenerator.prepare()
        }
        onLongPressCandidate?(entry.engineIndex, entry.text)
    }

    private func applyTheme() {
        let isDark = traitCollection.userInterfaceStyle == .dark
        backgroundColor = isDark
            ? UIColor(white: 0.14, alpha: 0.96)
            : UIColor(red: 0.87, green: 0.89, blue: 0.92, alpha: 0.96)
        let divColor = isDark
            ? UIColor.white.withAlphaComponent(0.14)
            : UIColor.black.withAlphaComponent(0.12)
        topDivider.backgroundColor = divColor
        toneDivider.backgroundColor = divColor
        updateToneButtonStyles()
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
