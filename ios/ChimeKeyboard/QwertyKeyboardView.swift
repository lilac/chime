import UIKit

/// Pure UIKit 26-key QWERTY + Number (`123`) + Symbol (`#+=`) keyboard view with:
/// - 2D touchscreen `(dx, dy)` Gaussian neighbor calculation (`DES-359 §4.2`)
/// - Spacebar long-press trackpad cursor sliding
/// - Long-press Backspace repeat + accelerated word deletion
/// - Light haptic feedback & automatic light/dark trait adaptation
@MainActor
final class QwertyKeyboardView: UIView, UIInputViewAudioFeedback {
    var enableInputClicksWhenVisible: Bool { true }
    enum Page {
        case letters
        case numbers
        case symbols
    }

    enum ShiftState {
        case off
        case shifted
        case capsLock
    }

    struct KeySpec {
        enum Kind: Equatable {
            case letter(String)
            case symbol(String)
            case quickPunct
            case shift
            case backspace
            case switchPage(Page, String)
            case globe
            case toggleChineseEnglish
            case space
            case returnKey
        }

        let label: String
        let kind: Kind
        let widthWeight: CGFloat
    }

    var onLetterTap: ((_ ascii: UInt8, _ shifted: Bool, _ neighbors: [ChimeTouchNeighbor]) -> Void)?
    var onSymbolTap: ((_ text: String) -> Void)?
    var onSpaceTap: (() -> Void)?
    var onSpaceSwipeRight: (() -> Void)?
    var onReturnTap: (() -> Void)?
    var onBackspaceTap: ((_ deleteWord: Bool) -> Void)?
    var onBackspaceSwipeLeftClear: (() -> Void)?
    var onGlobeTap: (() -> Void)?
    var onToggleChineseEnglish: (() -> Void)?
    var onCursorSlide: ((_ characterOffset: Int) -> Void)?
    var onOneHandedModeChanged: ((ChimeOneHandedMode) -> Void)?

    var hasPendingGhostContinuation: Bool = false
    var isComposingPreedit: Bool = false {
        didSet {
            if oldValue != isComposingPreedit {
                updateDynamicLabels()
            }
        }
    }
    var activeKeyboardType: UIKeyboardType = .default {
        didSet {
            if oldValue != activeKeyboardType {
                updateDynamicLabels()
            }
        }
    }
    var oneHandedMode: ChimeOneHandedMode = .off {
        didSet {
            if oldValue != oneHandedMode {
                setNeedsLayout()
            }
        }
    }
    var hapticsEnabled: Bool = true
    var needsGlobeKey: Bool = true {
        didSet {
            if oldValue != needsGlobeKey {
                rebuildKeys()
            }
        }
    }
    var isEnglishMode: Bool = false {
        didSet {
            if oldValue != isEnglishMode {
                updateDynamicLabels()
            }
        }
    }
    var isChinesePunctuation: Bool = true {
        didSet {
            if oldValue != isChinesePunctuation {
                if currentPage != .letters {
                    rebuildKeys()
                } else {
                    updateDynamicLabels()
                }
            }
        }
    }
    var returnKeyTitle: String = "换行" {
        didSet {
            if oldValue != returnKeyTitle {
                updateDynamicLabels()
            }
        }
    }
    var isPrimaryReturnAction: Bool = false {
        didSet {
            if oldValue != isPrimaryReturnAction {
                applyTheme()
            }
        }
    }
    var swipeUpNumbersEnabled: Bool = true {
        didSet {
            if oldValue != swipeUpNumbersEnabled {
                updateDynamicLabels()
            }
        }
    }
    var swipeUpSymbolsEnabled: Bool = true {
        didSet {
            if oldValue != swipeUpSymbolsEnabled {
                updateDynamicLabels()
            }
        }
    }
    /// 26-bit lowercase ASCII mask (`bit 0 = 'a' .. bit 25 = 'z'`) of valid next Pinyin/Shuangpin
    /// continuation letters fed by `ChimeEngineBridge` (`0` = neutral, no prior bonus).
    var validNextKeyMask: UInt32 = 0
    /// Active Pinyin / Shuangpin scheme; when not `.full` on the `.letters` page, keycaps show
    /// subtle top-right corner Shuangpin final/initial sub-labels.
    var shuangpinScheme: ChimePinyinScheme = .full {
        didSet {
            if oldValue != shuangpinScheme {
                updateDynamicLabels()
            }
        }
    }

    // Online per-key 2D anisotropic Gaussian touch model (`DES-370` + Empirical Bayes shrinkage):
    // tracks personal thumb mean `(muX, muY)` AND directional dispersion `(varX, varY)` per key.
    private struct KeyOffsetEMA: Codable, Equatable {
        var muX: Double
        var muY: Double
        var varX: Double
        var varY: Double
        var count: Int

        init(
            muX: Double = 0,
            muY: Double = 0,
            varX: Double = QwertyKeyboardView.priorTouchVariance,
            varY: Double = QwertyKeyboardView.priorTouchVariance,
            count: Int = 0
        ) {
            self.muX = muX
            self.muY = muY
            self.varX = varX
            self.varY = varY
            self.count = count
        }

        private enum CodingKeys: String, CodingKey {
            case muX, muY, varX, varY, count
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.muX = try c.decode(Double.self, forKey: .muX)
            self.muY = try c.decode(Double.self, forKey: .muY)
            self.varX = try c.decodeIfPresent(Double.self, forKey: .varX) ?? QwertyKeyboardView.priorTouchVariance
            self.varY = try c.decodeIfPresent(Double.self, forKey: .varY) ?? QwertyKeyboardView.priorTouchVariance
            self.count = try c.decodeIfPresent(Int.self, forKey: .count) ?? 0
        }
    }
    private struct PendingTouchSample {
        let key: String
        let normDX: Double
        let normDY: Double
    }
    static let touchCalibrationDefaultsKey = "touchCalibrationV1"
    private static let calibrationEMAAlpha: Double = 0.04
    nonisolated private static let priorTouchVariance: Double = 0.27 // sigma ≈ 0.52 key pitches
    private static let minTouchVariance: Double = 0.10   // sigma ≈ 0.32 key pitches
    private static let maxTouchVariance: Double = 0.55   // sigma ≈ 0.74 key pitches
    private static let variancePriorStrength: Double = 8.0
    private static let maxCalibratedNormOffsetX: Double = 0.25
    private static let maxCalibratedNormOffsetY: Double = 0.28

    private var keyCalibration: [String: KeyOffsetEMA] = [:]
    private var pendingTouchSamples: [PendingTouchSample] = []
    private var sequenceHadBackspace: Bool = false
    private var commitsSinceCalibrationPersist: Int = 0

    private var currentPage: Page = .letters
    private var shiftState: ShiftState = .off
    private var lastShiftTapTime: TimeInterval = 0

    private final class KeyCapView: UIView {
        let spec: KeySpec
        let label = UILabel()
        let subLabel = UILabel()
        let iconView = UIImageView()

        init(spec: KeySpec) {
            self.spec = spec
            super.init(frame: .zero)
            layer.cornerRadius = 8.5
            layer.cornerCurve = .continuous
            layer.shadowColor = UIColor.black.cgColor
            layer.shadowOffset = CGSize(width: 0, height: 1)
            layer.shadowRadius = 1.0
            layer.shadowOpacity = 0.14
            isUserInteractionEnabled = false

            label.textAlignment = .center
            label.adjustsFontSizeToFitWidth = true
            label.minimumScaleFactor = 0.72
            addSubview(label)

            subLabel.textAlignment = .right
            subLabel.font = .systemFont(ofSize: 8.5, weight: .medium)
            subLabel.adjustsFontSizeToFitWidth = true
            subLabel.minimumScaleFactor = 0.65
            subLabel.isHidden = true
            addSubview(subLabel)

            iconView.contentMode = .scaleAspectFit
            addSubview(iconView)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) {
            fatalError("init(coder:) is not supported")
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            layer.shadowPath = UIBezierPath(roundedRect: bounds, cornerRadius: 8.5).cgPath
            // Keep primary letters centered cleanly at full size even when a subtle corner
            // sub-label (top-row swipe digit or Shuangpin hint) is shown.
            label.frame = bounds.insetBy(dx: 2, dy: 2)
            if !subLabel.isHidden {
                subLabel.frame = CGRect(x: 3, y: 2, width: max(0, bounds.width - 6.5), height: 10)
            }
            let iconSide = min(bounds.width, bounds.height) * 0.48
            iconView.frame = CGRect(
                x: (bounds.width - iconSide) * 0.5,
                y: (bounds.height - iconSide) * 0.5,
                width: iconSide,
                height: iconSide
            )
        }
    }

    private var keyCaps: [KeyCapView] = []
    private var rowSpecs: [[KeySpec]] = []
    private var normalLetterBg: UIColor = .white
    private var normalActionBg: UIColor = UIColor(red: 0.68, green: 0.71, blue: 0.76, alpha: 1.0)
    private var pressedBg: UIColor = UIColor(white: 0.82, alpha: 1.0)

    // Elevated iOS-style key pop-up preview callout with brief post-lift dwell
    private let popupContainer = UIView()
    private let popupBubble = UILabel()
    private var popupHideWorkItem: DispatchWorkItem?

    // Multi-touch rollover tracking (enables native two-thumb overlapping typing)
    private struct TrackedTouch {
        let initialCap: KeyCapView
        var cap: KeyCapView
        var startPoint: CGPoint
        var lastPoint: CGPoint
        var committedEarly: Bool = false
        var swipedUpDigit: String?
    }
    private static let topRowSwipeDigits: [String: String] = [
        "q": "1", "w": "2", "e": "3", "r": "4", "t": "5",
        "y": "6", "u": "7", "i": "8", "o": "9", "p": "0",
    ]
    private static let midRowSwipeSymbolsZh: [String: String] = [
        "a": "@", "s": "#", "d": "¥", "f": "%", "g": "&",
        "h": "*", "j": "（", "k": "）", "l": "/",
    ]
    private static let midRowSwipeSymbolsEn: [String: String] = [
        "a": "@", "s": "#", "d": "$", "f": "%", "g": "&",
        "h": "*", "j": "(", "k": ")", "l": "/",
    ]
    private static let botRowSwipeSymbolsZh: [String: String] = [
        "z": "-", "x": "_", "c": "：", "v": "；", "b": "'", "n": "“", "m": "？",
    ]
    private static let botRowSwipeSymbolsEn: [String: String] = [
        "z": "-", "x": "_", "c": ":", "v": ";", "b": "'", "n": "\"", "m": "?",
    ]
    /// Deliberate slide distance required before a held letter key switches to a hovered neighbor.
    /// Prevents fast thumb roll-off during lift from accidentally triggering an adjacent key.
    private static let letterSlideUnlockDistance: CGFloat = 26
    private var trackedTouches: [UITouch: TrackedTouch] = [:]
    private weak var spaceTrackpadTouch: UITouch?
    private weak var backspaceTouch: UITouch?
    private var backspaceStartedWithPreedit: Bool = false
    private var backspaceSwipedLeftClear: Bool = false
    private var backspacePreeditBrakeUntil: CFTimeInterval = 0
    /// Tracks a `123` one-stroke press-drag-release gesture so releasing on any symbol/digit
    /// inserts it and immediately snaps back to `.letters` (`RES-150 Wave 12b`).
    private weak var oneStrokeNumbersTouch: UITouch?
    private var oneStrokeDraggedOntoSymbol: Bool = false
    /// Tracks a `Shift` one-stroke press-drag-release gesture (Apple native Shift-to-letter).
    private weak var oneStrokeShiftTouch: UITouch?
    private var oneStrokeShiftDraggedOntoLetter: Bool = false

    // One-handed portrait dock side controls (`flip` + `expand to full width`)
    private let oneHandedFlipButton = UIButton(type: .system)
    private let oneHandedExpandButton = UIButton(type: .system)

    // Backspace repeat timer
    private var backspaceTimer: Timer?
    private var backspaceTickCount: Int = 0

    // Spacebar trackpad cursor slide
    private var spaceTrackpadTimer: Timer?
    private var isSpaceTrackpadActive: Bool = false
    private var spaceTrackpadAnchorX: CGFloat = 0

    // Single reusable haptic generator (zero per-tap allocation)
    private let impactGenerator = UIImpactFeedbackGenerator(style: .light)

    override init(frame: CGRect) {
        super.init(frame: frame)
        isMultipleTouchEnabled = true
        clipsToBounds = false
        reloadTouchCalibration()
        impactGenerator.prepare()
        setupPopupBubble()
        setupOneHandedControls()
        rebuildKeys()
        registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (self: Self, _) in
            self.applyTheme()
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    private func setupPopupBubble() {
        popupContainer.isHidden = true
        popupContainer.isUserInteractionEnabled = false
        popupContainer.layer.shadowColor = UIColor.black.cgColor
        popupContainer.layer.shadowOffset = CGSize(width: 0, height: 2)
        popupContainer.layer.shadowRadius = 5
        popupContainer.layer.shadowOpacity = 0.22
        addSubview(popupContainer)

        popupBubble.textAlignment = .center
        popupBubble.font = .systemFont(ofSize: 32, weight: .regular)
        popupBubble.layer.cornerRadius = 10
        popupBubble.layer.masksToBounds = true
        popupBubble.layer.borderWidth = 0.5
        popupBubble.isUserInteractionEnabled = false
        popupContainer.addSubview(popupBubble)
    }

    private func setupOneHandedControls() {
        let cfg = UIImage.SymbolConfiguration(pointSize: 17, weight: .semibold)
        oneHandedFlipButton.setImage(UIImage(systemName: "arrow.left.arrow.right", withConfiguration: cfg), for: .normal)
        oneHandedFlipButton.layer.cornerRadius = 10
        oneHandedFlipButton.accessibilityLabel = "切换左右单手方向"
        oneHandedFlipButton.isHidden = true
        oneHandedFlipButton.addTarget(self, action: #selector(handleOneHandedFlipTap), for: .touchUpInside)
        addSubview(oneHandedFlipButton)

        oneHandedExpandButton.setImage(UIImage(systemName: "arrow.up.left.and.arrow.down.right", withConfiguration: cfg), for: .normal)
        oneHandedExpandButton.layer.cornerRadius = 10
        oneHandedExpandButton.accessibilityLabel = "恢复全宽键盘"
        oneHandedExpandButton.isHidden = true
        oneHandedExpandButton.addTarget(self, action: #selector(handleOneHandedExpandTap), for: .touchUpInside)
        addSubview(oneHandedExpandButton)
    }

    @objc private func handleOneHandedFlipTap() {
        fireKeyFeedback(isAction: true)
        let next: ChimeOneHandedMode = (oneHandedMode == .left) ? .right : .left
        oneHandedMode = next
        onOneHandedModeChanged?(next)
    }

    @objc private func handleOneHandedExpandTap() {
        fireKeyFeedback(isAction: true)
        oneHandedMode = .off
        onOneHandedModeChanged?(.off)
    }

    /// Switches keyboard page cleanly (e.g. auto-entering `.numbers` T9 numpad for `.numberPad`).
    func switchToPage(_ page: Page) {
        guard currentPage != page else { return }
        currentPage = page
        rebuildKeys()
    }

    /// Applies automatic Shift capitalization state in English mode without overwriting CapsLock.
    func applyAutoShift(_ shouldShift: Bool) {
        guard currentPage == .letters, shiftState != .capsLock else { return }
        let target: ShiftState = shouldShift ? .shifted : .off
        if shiftState != target {
            shiftState = target
            updateDynamicLabels()
        }
    }

    private func buildRowSpecs() -> [[KeySpec]] {
        let bottomRow: [KeySpec] = {
            var row: [KeySpec] = []
            switch currentPage {
            case .letters:
                row.append(KeySpec(label: "123", kind: .switchPage(.numbers, "123"), widthWeight: 1.18))
            case .numbers, .symbols:
                row.append(KeySpec(label: "ABC", kind: .switchPage(.letters, "ABC"), widthWeight: 1.18))
            }
            if needsGlobeKey {
                row.append(KeySpec(label: "", kind: .globe, widthWeight: 1.05))
            }
            row.append(KeySpec(label: isEnglishMode ? "中" : "En", kind: .toggleChineseEnglish, widthWeight: 1.18))
            if currentPage == .letters {
                row.append(KeySpec(label: isEnglishMode ? "space" : "空格", kind: .space, widthWeight: needsGlobeKey ? 3.55 : 4.60))
                row.append(KeySpec(label: (isChinesePunctuation && !isEnglishMode) ? "，" : ",", kind: .quickPunct, widthWeight: 0.90))
            } else {
                row.append(KeySpec(label: isEnglishMode ? "space" : "空格", kind: .space, widthWeight: needsGlobeKey ? 4.45 : 5.50))
            }
            row.append(KeySpec(label: returnKeyTitle, kind: .returnKey, widthWeight: 2.30))
            return row
        }()

        switch currentPage {
        case .letters:
            let r0 = ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"].map {
                KeySpec(label: $0, kind: .letter($0), widthWeight: 1.0)
            }
            let r1 = ["a", "s", "d", "f", "g", "h", "j", "k", "l"].map {
                KeySpec(label: $0, kind: .letter($0), widthWeight: 1.0)
            }
            var r2: [KeySpec] = [KeySpec(label: "", kind: .shift, widthWeight: 1.45)]
            r2.append(contentsOf: ["z", "x", "c", "v", "b", "n", "m"].map {
                KeySpec(label: $0, kind: .letter($0), widthWeight: 1.0)
            })
            r2.append(KeySpec(label: "", kind: .backspace, widthWeight: 1.45))
            return [r0, r1, r2, bottomRow]

        case .numbers:
            // Large thumb-friendly 3x4 T9 Numpad with left punctuation column and right action
            // column (mirrors WeType/Sogou/iOS native numpad ergonomics).
            let useZh = isChinesePunctuation && !isEnglishMode
            let r0: [KeySpec] = [
                KeySpec(label: useZh ? "，" : ",", kind: .symbol(useZh ? "，" : ","), widthWeight: 0.95),
                KeySpec(label: "1", kind: .symbol("1"), widthWeight: 1.30),
                KeySpec(label: "2", kind: .symbol("2"), widthWeight: 1.30),
                KeySpec(label: "3", kind: .symbol("3"), widthWeight: 1.30),
                KeySpec(label: "", kind: .backspace, widthWeight: 1.15),
            ]
            let r1: [KeySpec] = [
                KeySpec(label: useZh ? "。" : ".", kind: .symbol(useZh ? "。" : "."), widthWeight: 0.95),
                KeySpec(label: "4", kind: .symbol("4"), widthWeight: 1.30),
                KeySpec(label: "5", kind: .symbol("5"), widthWeight: 1.30),
                KeySpec(label: "6", kind: .symbol("6"), widthWeight: 1.30),
                KeySpec(label: isEnglishMode ? "space" : "空格", kind: .space, widthWeight: 1.15),
            ]
            let r2: [KeySpec] = [
                KeySpec(label: useZh ? "？" : "?", kind: .symbol(useZh ? "？" : "?"), widthWeight: 0.95),
                KeySpec(label: "7", kind: .symbol("7"), widthWeight: 1.30),
                KeySpec(label: "8", kind: .symbol("8"), widthWeight: 1.30),
                KeySpec(label: "9", kind: .symbol("9"), widthWeight: 1.30),
                KeySpec(label: useZh ? "：" : "@", kind: .symbol(useZh ? "：" : "@"), widthWeight: 1.15),
            ]
            let r3: [KeySpec] = [
                KeySpec(label: "ABC", kind: .switchPage(.letters, "ABC"), widthWeight: 1.15),
                KeySpec(label: "#+=", kind: .switchPage(.symbols, "#+="), widthWeight: 1.15),
                KeySpec(label: "0", kind: .symbol("0"), widthWeight: 1.30),
                KeySpec(label: ".", kind: .symbol("."), widthWeight: 1.10),
                KeySpec(label: returnKeyTitle, kind: .returnKey, widthWeight: 1.30),
            ]
            return [r0, r1, r2, r3]

        case .symbols:
            let useZh = isChinesePunctuation && !isEnglishMode
            let r0Chars = useZh
                ? ["（", "）", "「", "」", "《", "》", "【", "】", "“", "”"]
                : ["[", "]", "{", "}", "#", "%", "^", "*", "+", "="]
            let r1Chars = useZh
                ? ["-", "/", "：", "；", "、", "！", "¥", "@", "…", "—"]
                : ["_", "\\", "|", "~", "<", ">", "$", "&", "@", "\""]
            let r2Chars = useZh
                ? ["(", ")", "#", "%", "+", "="]
                : ["'", "`", ":", ";", "!", "?"]
            let r0 = r0Chars.map { KeySpec(label: $0, kind: .symbol($0), widthWeight: 1.0) }
            let r1 = r1Chars.map { KeySpec(label: $0, kind: .symbol($0), widthWeight: 1.0) }
            var r2: [KeySpec] = [KeySpec(label: "123", kind: .switchPage(.numbers, "123"), widthWeight: 1.5)]
            r2.append(contentsOf: r2Chars.map { KeySpec(label: $0, kind: .symbol($0), widthWeight: 1.15) })
            r2.append(KeySpec(label: "", kind: .backspace, widthWeight: 1.5))
            return [r0, r1, r2, bottomRow]
        }
    }

    private func rebuildKeys(preservingOneStrokeTouch: UITouch? = nil) {
        stopBackspaceRepeat()
        cancelSpaceTrackpadTimer()
        isSpaceTrackpadActive = false
        if preservingOneStrokeTouch == nil {
            trackedTouches.removeAll(keepingCapacity: true)
            oneStrokeNumbersTouch = nil
            oneStrokeDraggedOntoSymbol = false
            oneStrokeShiftTouch = nil
            oneStrokeShiftDraggedOntoLetter = false
        }
        spaceTrackpadTouch = nil
        backspaceTouch = nil
        hidePopupImmediately()
        for cap in keyCaps {
            cap.removeFromSuperview()
        }
        keyCaps.removeAll(keepingCapacity: true)
        rowSpecs = buildRowSpecs()

        for row in rowSpecs {
            for spec in row {
                let cap = KeyCapView(spec: spec)
                addSubview(cap)
                keyCaps.append(cap)
            }
        }
        bringSubviewToFront(oneHandedFlipButton)
        bringSubviewToFront(oneHandedExpandButton)
        bringSubviewToFront(popupContainer)
        applyTheme()
        updateDynamicLabels()
        setNeedsLayout()
        if preservingOneStrokeTouch != nil {
            layoutIfNeeded()
        }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let rows = rowSpecs.count
        guard rows > 0, bounds.width > 0, bounds.height > 0 else { return }

        // Support portrait one-handed dock mode on iPhone (width < 520 pt).
        let isPortraitOneHanded = oneHandedMode != .off && bounds.width < 520 && bounds.width > 320
        let dockWidth: CGFloat = isPortraitOneHanded ? max(306, floor(bounds.width * 0.82)) : bounds.width
        let dockOriginX: CGFloat = {
            guard isPortraitOneHanded else { return 0 }
            return (oneHandedMode == .right) ? (bounds.width - dockWidth) : 0
        }()

        if isPortraitOneHanded {
            let gutterWidth = bounds.width - dockWidth
            let gutterX: CGFloat = (oneHandedMode == .right) ? 0 : dockWidth
            let btnSize = min(44, max(34, gutterWidth - 12))
            let btnX = gutterX + (gutterWidth - btnSize) * 0.5
            let midY = bounds.height * 0.5
            oneHandedExpandButton.frame = CGRect(x: btnX, y: midY - btnSize - 8, width: btnSize, height: btnSize)
            oneHandedFlipButton.frame = CGRect(x: btnX, y: midY + 8, width: btnSize, height: btnSize)
            oneHandedExpandButton.isHidden = false
            oneHandedFlipButton.isHidden = false
        } else {
            oneHandedExpandButton.isHidden = true
            oneHandedFlipButton.isHidden = true
        }

        // Pixel-matched to Apple iOS 26 portrait Pinyin geometry (measured on 440pt Pro Max:
        // hPad=7.0, keyGapX=6.67, keyGapY=11.0, rowHeight=45.0, Shift/Backspace=49.5, safetyGap=15.0)
        // and scaled smoothly across all iPhone widths (375 / 393 / 402 / 430 / 440 pt).
        let hPad: CGFloat = min(7.0, max(4.0, (dockWidth * 0.0158).rounded(.toNearestOrAwayFromZero)))
        let keyGapX: CGFloat = min(6.5, max(4.5, ((dockWidth * 0.0152) * 2).rounded() / 2))
        let isLandscape = bounds.height < 185
        let vPadTop: CGFloat = isLandscape ? 3 : 4
        let vPadBottom: CGFloat = 1
        let keyGapY: CGFloat = isLandscape ? 7.0 : 11.0

        let usableHeight = bounds.height - vPadTop - vPadBottom - keyGapY * CGFloat(rows - 1)
        let rowHeight = max(32, usableHeight / CGFloat(rows))

        let fullRowWidth = dockWidth - hPad * 2
        let uniformLetterWidth = (fullRowWidth - keyGapX * 9) / 10

        var capIndex = 0
        for (rIdx, row) in rowSpecs.enumerated() {
            let y = vPadTop + CGFloat(rIdx) * (rowHeight + keyGapY)

            if currentPage == .letters && rIdx == 1 && row.count == 9 {
                // Row 1 (`A..L`): centered 9 keys at exact `uniformLetterWidth`.
                let lettersSpan = uniformLetterWidth * 9 + keyGapX * 8
                var x = dockOriginX + (dockWidth - lettersSpan) * 0.5
                for _ in row {
                    if capIndex < keyCaps.count {
                        keyCaps[capIndex].frame = CGRect(x: x, y: y, width: uniformLetterWidth, height: rowHeight)
                    }
                    x += uniformLetterWidth + keyGapX
                    capIndex += 1
                }
                continue
            }

            if currentPage == .letters && rIdx == 2 && row.count == 9 {
                // Row 2 (`Shift` + `Z..M` + `Backspace`): center 7 letter keys at exact
                // `uniformLetterWidth`, with Apple-exact ~15 pt safety gap and ~49.5 pt side keys.
                let lettersSpan = uniformLetterWidth * 7 + keyGapX * 6
                let lettersLeft = (dockWidth - lettersSpan) * 0.5
                let sideBudget = lettersLeft - hPad
                let safetyGap = min(15.0, max(keyGapX, sideBudget - 49.5))
                let sideKeyWidth = max(34, sideBudget - safetyGap)

                // Shift key (left)
                if capIndex < keyCaps.count {
                    keyCaps[capIndex].frame = CGRect(x: dockOriginX + hPad, y: y, width: sideKeyWidth, height: rowHeight)
                }
                capIndex += 1

                // Z..M centered
                var x = dockOriginX + lettersLeft
                for _ in 0..<7 {
                    if capIndex < keyCaps.count {
                        keyCaps[capIndex].frame = CGRect(x: x, y: y, width: uniformLetterWidth, height: rowHeight)
                    }
                    x += uniformLetterWidth + keyGapX
                    capIndex += 1
                }

                // Backspace key (right)
                if capIndex < keyCaps.count {
                    keyCaps[capIndex].frame = CGRect(
                        x: dockOriginX + dockWidth - hPad - sideKeyWidth,
                        y: y,
                        width: sideKeyWidth,
                        height: rowHeight
                    )
                }
                capIndex += 1
                continue
            }

            let totalWeight = row.reduce(CGFloat(0)) { $0 + $1.widthWeight }
            let totalGaps = keyGapX * CGFloat(max(0, row.count - 1))
            let unitWidth = (fullRowWidth - totalGaps) / max(1, totalWeight)

            var x = dockOriginX + hPad
            for spec in row {
                let w = unitWidth * spec.widthWeight
                if capIndex < keyCaps.count {
                    keyCaps[capIndex].frame = CGRect(x: x, y: y, width: w, height: rowHeight)
                }
                x += w + keyGapX
                capIndex += 1
            }
        }
    }

    private func baseBackgroundColor(for cap: KeyCapView) -> UIColor {
        switch cap.spec.kind {
        case .letter, .symbol, .quickPunct, .space:
            return normalLetterBg
        case .returnKey:
            return isPrimaryReturnAction ? .systemBlue : normalActionBg
        case .shift:
            return (shiftState == .off) ? normalActionBg : normalLetterBg
        default:
            return normalActionBg
        }
    }

    private func applyTheme() {
        let isDark = traitCollection.userInterfaceStyle == .dark
        backgroundColor = .clear

        normalLetterBg = isDark ? UIColor(white: 0.36, alpha: 1.0) : .white
        normalActionBg = isDark ? UIColor(white: 0.27, alpha: 1.0) : UIColor(white: 0.96, alpha: 1.0)
        pressedBg = isDark ? UIColor(white: 0.50, alpha: 1.0) : UIColor(white: 0.84, alpha: 1.0)
        let fg: UIColor = isDark ? .white : .label

        popupBubble.backgroundColor = normalLetterBg
        popupBubble.textColor = fg
        popupBubble.layer.borderColor = (isDark ? UIColor.white : UIColor.black).withAlphaComponent(0.16).cgColor

        let subFg: UIColor = isDark ? UIColor.white.withAlphaComponent(0.38) : UIColor.secondaryLabel.withAlphaComponent(0.45)
        let oneHandedBg = isDark ? UIColor.white.withAlphaComponent(0.12) : UIColor.black.withAlphaComponent(0.07)
        for btn in [oneHandedFlipButton, oneHandedExpandButton] {
            btn.backgroundColor = oneHandedBg
            btn.tintColor = fg
        }
        for cap in keyCaps {
            cap.backgroundColor = baseBackgroundColor(for: cap)
            cap.subLabel.textColor = subFg
            let trackpadDimAlpha: CGFloat = (isSpaceTrackpadActive && cap.spec.kind != .space) ? 0.08 : 1.0
            cap.label.alpha = trackpadDimAlpha
            cap.subLabel.alpha = trackpadDimAlpha
            cap.iconView.alpha = trackpadDimAlpha
            switch cap.spec.kind {
            case .returnKey:
                let activePrimary = isPrimaryReturnAction && !isComposingPreedit
                let returnFg: UIColor = activePrimary ? .white : fg
                cap.label.textColor = returnFg
                cap.iconView.tintColor = returnFg
                cap.backgroundColor = activePrimary ? .systemBlue : normalActionBg
            case .shift:
                cap.iconView.tintColor = (shiftState == .off) ? fg : (isDark ? .white : .systemBlue)
            default:
                cap.label.textColor = fg
                cap.iconView.tintColor = fg
            }
        }
    }

    private func swipeUpSymbol(for letter: String) -> String? {
        if swipeUpNumbersEnabled, let digit = Self.topRowSwipeDigits[letter] {
            return digit
        }
        guard swipeUpSymbolsEnabled else { return nil }
        let useZh = isChinesePunctuation && !isEnglishMode
        if let mid = (useZh ? Self.midRowSwipeSymbolsZh : Self.midRowSwipeSymbolsEn)[letter] {
            return mid
        }
        return (useZh ? Self.botRowSwipeSymbolsZh : Self.botRowSwipeSymbolsEn)[letter]
    }

    private func updateDynamicLabels() {
        let iconCfg = UIImage.SymbolConfiguration(pointSize: 18.5, weight: .medium)
        let showShuangpinHints = currentPage == .letters && !isEnglishMode && shuangpinScheme != .full
        for cap in keyCaps {
            cap.subLabel.text = nil
            cap.subLabel.isHidden = true
            switch cap.spec.kind {
            case .letter(let ch):
                cap.iconView.image = nil
                cap.label.text = (shiftState == .off) ? ch : ch.uppercased()
                cap.label.font = .systemFont(ofSize: showShuangpinHints ? 21.5 : 25.0, weight: .regular)
                if showShuangpinHints, let hint = Self.shuangpinSubLabel(for: ch, scheme: shuangpinScheme) {
                    cap.subLabel.text = hint
                    cap.subLabel.isHidden = false
                } else if currentPage == .letters, let sym = swipeUpSymbol(for: ch) {
                    cap.subLabel.text = sym
                    cap.subLabel.isHidden = false
                }
                cap.setNeedsLayout()
            case .symbol(let s):
                cap.iconView.image = nil
                cap.label.text = s
                let isBigDigit = currentPage == .numbers && s.count == 1 && (s.first?.isNumber == true)
                cap.label.font = .systemFont(ofSize: isBigDigit ? 25 : 22, weight: .regular)
            case .quickPunct:
                let useZh = isChinesePunctuation && !isEnglishMode
                cap.iconView.image = nil
                switch activeKeyboardType {
                case .URL:
                    cap.label.text = "."
                    cap.subLabel.text = "/"
                case .emailAddress:
                    cap.label.text = "@"
                    cap.subLabel.text = "."
                default:
                    cap.label.text = useZh ? "，" : ","
                    cap.subLabel.text = useZh ? "。" : "."
                }
                cap.label.font = .systemFont(ofSize: 21, weight: .medium)
                cap.subLabel.isHidden = false
                cap.setNeedsLayout()
            case .shift:
                cap.label.text = nil
                let symbol: String
                switch shiftState {
                case .off: symbol = "shift"
                case .shifted: symbol = "shift.fill"
                case .capsLock: symbol = "capslock.fill"
                }
                cap.iconView.image = UIImage(systemName: symbol, withConfiguration: iconCfg)
            case .backspace:
                cap.label.text = nil
                cap.iconView.image = UIImage(systemName: "delete.left", withConfiguration: iconCfg)
            case .globe:
                cap.label.text = nil
                cap.iconView.image = UIImage(systemName: "globe", withConfiguration: iconCfg)
            case .toggleChineseEnglish:
                cap.iconView.image = nil
                cap.label.text = isEnglishMode ? "中" : "En"
                cap.label.font = .systemFont(ofSize: 16, weight: .medium)
            case .space:
                cap.iconView.image = nil
                cap.label.text = isSpaceTrackpadActive
                    ? "◀ 滑动移动光标 ▶"
                    : (isEnglishMode ? "space" : "空格")
                cap.label.font = .systemFont(ofSize: 16, weight: .regular)
            case .returnKey:
                cap.iconView.image = nil
                cap.label.text = isComposingPreedit ? "确认" : returnKeyTitle
                cap.label.font = .systemFont(ofSize: 16, weight: .semibold)
            case .switchPage(_, let title):
                cap.iconView.image = nil
                cap.label.text = title
                cap.label.font = .systemFont(ofSize: 16, weight: .medium)
            }
        }
        applyTheme()
    }

    // MARK: - Shuangpin Keycap Sub-Labels

    private static func shuangpinSubLabel(for letter: String, scheme: ChimePinyinScheme) -> String? {
        let key = letter.lowercased()
        switch scheme.rawValue.lowercased() {
        case "xiaohe":
            return xiaoheSubLabels[key]
        case "ziranma":
            return ziranmaSubLabels[key]
        case "microsoft":
            return microsoftSubLabels[key]
        case "smartabc", "abc":
            return smartABCSubLabels[key]
        case "sogou":
            return sogouSubLabels[key]
        default:
            return nil
        }
    }

    private static let xiaoheSubLabels: [String: String] = [
        "q": "iu", "w": "ei", "r": "uan", "t": "ue", "y": "un", "u": "sh", "i": "ch", "o": "uo", "p": "ie",
        "s": "ong", "d": "ai", "f": "en", "g": "eng", "h": "ang", "j": "an", "k": "ing", "l": "iang",
        "z": "ou", "x": "ia", "c": "ao", "v": "zh·ui", "b": "in", "n": "iao", "m": "ian",
    ]

    private static let ziranmaSubLabels: [String: String] = [
        "q": "iu", "w": "ia", "r": "uan", "t": "ue", "y": "ing", "u": "sh", "i": "ch", "o": "uo", "p": "un",
        "s": "ong", "d": "iang", "f": "en", "g": "eng", "h": "ang", "j": "an", "k": "ao", "l": "ai",
        "z": "ei", "x": "ie", "c": "iao", "v": "zh·ui", "b": "ou", "n": "in", "m": "ian",
    ]

    private static let microsoftSubLabels: [String: String] = [
        "q": "iu", "w": "ia", "r": "uan", "t": "ve", "y": "uai", "u": "sh", "i": "ch", "o": "uo", "p": "un",
        "s": "ong", "d": "iang", "f": "en", "g": "eng", "h": "ang", "j": "an", "k": "ao", "l": "ai",
        "z": "ei", "x": "ie", "c": "iao", "v": "zh·ui", "b": "ou", "n": "in", "m": "ian",
    ]

    private static let smartABCSubLabels: [String: String] = [
        "q": "ei", "w": "ian", "e": "ch", "r": "iu", "t": "iang", "y": "ing", "o": "uo", "p": "uan",
        "a": "zh", "s": "ong", "d": "ia", "f": "en", "g": "eng", "h": "ang", "j": "an", "k": "ao", "l": "ai",
        "z": "iao", "x": "ie", "c": "in", "v": "sh", "b": "ou", "n": "un", "m": "ue",
    ]

    private static let sogouSubLabels: [String: String] = [
        "q": "iu", "w": "ia", "r": "uan", "t": "ue", "y": "uai", "u": "sh", "i": "ch", "o": "uo", "p": "un",
        "s": "ong", "d": "iang", "f": "en", "g": "eng", "h": "ang", "j": "an", "k": "ao", "l": "ai",
        "z": "ei", "x": "ie", "c": "iao", "v": "zh·ui", "b": "ou", "n": "in", "m": "ian",
    ]

    // MARK: - Online Per-Key Thumb-Offset EMA Calibration

    /// Commits buffered tap offsets into per-key EMA calibration when a candidate sequence
    /// commits cleanly without Backspace corrections (`DES-370`).
    func recordCleanCommitTouchSamples() {
        defer {
            pendingTouchSamples.removeAll(keepingCapacity: true)
            sequenceHadBackspace = false
        }
        guard !sequenceHadBackspace, !pendingTouchSamples.isEmpty else { return }

        let alpha = Self.calibrationEMAAlpha
        for sample in pendingTouchSamples {
            var cur = keyCalibration[sample.key] ?? KeyOffsetEMA()
            let resX = sample.normDX - cur.muX
            let resY = sample.normDY - cur.muY
            let nextX = cur.muX + alpha * resX
            let nextY = cur.muY + alpha * resY
            cur.muX = min(Self.maxCalibratedNormOffsetX, max(-Self.maxCalibratedNormOffsetX, nextX))
            cur.muY = min(Self.maxCalibratedNormOffsetY, max(-Self.maxCalibratedNormOffsetY, nextY))
            let nextVarX = (1.0 - alpha) * cur.varX + alpha * (resX * resX)
            let nextVarY = (1.0 - alpha) * cur.varY + alpha * (resY * resY)
            cur.varX = min(Self.maxTouchVariance, max(Self.minTouchVariance, nextVarX))
            cur.varY = min(Self.maxTouchVariance, max(Self.minTouchVariance, nextVarY))
            cur.count = min(cur.count + 1, 10_000)
            keyCalibration[sample.key] = cur
        }
        commitsSinceCalibrationPersist += 1
        if commitsSinceCalibrationPersist >= 10 {
            commitsSinceCalibrationPersist = 0
            persistTouchCalibration()
        }
    }

    /// Flushes any dirty per-key calibration offsets when the keyboard disappears.
    func flushTouchCalibrationIfNeeded() {
        guard commitsSinceCalibrationPersist > 0 else { return }
        commitsSinceCalibrationPersist = 0
        persistTouchCalibration()
    }

    /// Marks the active composition sequence as corrected via Backspace so noisy tap offsets are
    /// excluded from EMA calibration.
    func markBackspaceInCurrentSequence() {
        sequenceHadBackspace = true
        pendingTouchSamples.removeAll(keepingCapacity: true)
    }

    /// Drops buffered tap samples without updating calibration (e.g. session reset or secure field).
    func discardPendingTouchSamples() {
        pendingTouchSamples.removeAll(keepingCapacity: true)
        sequenceHadBackspace = false
    }

    /// Resets all persisted per-key thumb-offset EMA calibration back to geometric key centers.
    func resetTouchCalibration() {
        keyCalibration.removeAll(keepingCapacity: true)
        pendingTouchSamples.removeAll(keepingCapacity: true)
        sequenceHadBackspace = false
        ChimeAppGroup.sharedDefaults.removeObject(forKey: Self.touchCalibrationDefaultsKey)
    }

    /// Reloads persisted per-key thumb-offset EMA calibration from the shared App Group defaults.
    func reloadTouchCalibration() {
        guard let data = ChimeAppGroup.sharedDefaults.data(forKey: Self.touchCalibrationDefaultsKey),
              let decoded = try? JSONDecoder().decode([String: KeyOffsetEMA].self, from: data)
        else {
            keyCalibration.removeAll(keepingCapacity: true)
            return
        }
        keyCalibration = decoded
    }

    private func persistTouchCalibration() {
        guard let data = try? JSONEncoder().encode(keyCalibration) else { return }
        ChimeAppGroup.sharedDefaults.set(data, forKey: Self.touchCalibrationDefaultsKey)
    }

    private func calibratedCenter(
        for cap: KeyCapView,
        key: String,
        keyPitchX: CGFloat,
        keyPitchY: CGFloat
    ) -> CGPoint {
        guard let cal = keyCalibration[key] else { return cap.center }
        return CGPoint(
            x: cap.center.x + CGFloat(cal.muX) * keyPitchX,
            y: cap.center.y + CGFloat(cal.muY) * keyPitchY
        )
    }

    // MARK: - Touch Handling & Apple-Style Dynamic Hit-Target Gravity

    private func isValidNextLetter(_ ch: String) -> Bool {
        guard validNextKeyMask != 0,
              let ascii = ch.utf8.first,
              ascii >= 97 && ascii <= 122
        else { return false }
        return (validNextKeyMask & (1 << UInt32(ascii - 97))) != 0
    }

    override func point(inside point: CGPoint, with event: UIEvent?) -> Bool {
        // Extend slightly downward into the bottom bezel so low taps on Space/Return never drop.
        CGRect(
            x: bounds.minX,
            y: bounds.minY,
            width: bounds.width,
            height: bounds.height + 8
        ).contains(point)
    }

    private func hitKey(at point: CGPoint, applyGravity: Bool = true) -> KeyCapView? {
        guard !keyCaps.isEmpty else { return nil }
        // 1. Direct hit inside any visible keycap always wins deterministically — never visually
        // hijack an in-bounds tap onto an adjacent key (Rust's 2D Gaussian `touchNeighbors` handles
        // border ambiguity cleanly without fighting the user's eyes or breaking inline English).
        if let direct = keyCaps.first(where: { $0.frame.contains(point) }) {
            return direct
        }

        // 2. Apple-style row-first resolution with thumb-pad downward parallax compensation
        // (-2.5 pt): human thumbs touch slightly below their visual aim point, and side margins
        // beside `a`/`l` must stay locked to Row 1 (`a`/`l`) instead of jumping vertically.
        let effectiveY = point.y - 2.5
        var bestRowCaps: [KeyCapView] = []
        var bestRowDistY = CGFloat.greatestFiniteMagnitude
        var offset = 0
        for row in rowSpecs {
            let end = min(offset + row.count, keyCaps.count)
            guard offset < end else { continue }
            let slice = Array(keyCaps[offset..<end])
            offset = end
            let rowFrame = slice[0].frame
            let dy = max(rowFrame.minY - effectiveY, 0, effectiveY - rowFrame.maxY)
            if dy < bestRowDistY {
                bestRowDistY = dy
                bestRowCaps = slice
            }
        }
        guard !bestRowCaps.isEmpty else { return keyCaps.first }

        // 3. Within the locked row, pick the nearest key horizontally — guaranteeing 0% dropped
        // touches across the entire keyboard, with safety-gap bias away from Shift/Backspace/QuickPunct.
        var best: KeyCapView?
        var bestScore = CGFloat.greatestFiniteMagnitude
        for cap in bestRowCaps {
            let f = cap.frame
            let dx = max(f.minX - point.x, 0, point.x - f.maxX)
            var score = dx
            switch cap.spec.kind {
            case .letter(let ch):
                // Safety-gap bias: inside the ~15 pt Shift<->z / m<->Backspace gap, favor z & m.
                if applyGravity && dx <= 16 && (ch == "z" || ch == "m") {
                    score = max(0, score - 4.0)
                }
                if applyGravity && dx <= 8 && isValidNextLetter(ch) {
                    score = max(0, score - 1.5)
                }
            case .quickPunct:
                // Prevent Space/Return gutter taps from accidentally clipping `,`.
                if dx > 0 {
                    score += 2.0
                }
            default:
                break
            }
            if score < bestScore {
                bestScore = score
                best = cap
            }
        }
        return best ?? bestRowCaps.first
    }

    private func effectiveVariance(for key: String) -> (varX: Double, varY: Double) {
        guard let cal = keyCalibration[key], cal.count > 0 else {
            return (Self.priorTouchVariance, Self.priorTouchVariance)
        }
        let w = Double(cal.count) / (Double(cal.count) + Self.variancePriorStrength)
        let vx = (1.0 - w) * Self.priorTouchVariance + w * cal.varX
        let vy = (1.0 - w) * Self.priorTouchVariance + w * cal.varY
        return (vx, vy)
    }

    /// True 2D anisotropic Gaussian negative log-likelihood up to an additive constant:
    /// `0.5 * (dx^2 / varX + dy^2 / varY + ln(varX * varY))`.
    private func gaussianNLL(dx: Double, dy: Double, varX: Double, varY: Double) -> Double {
        0.5 * ((dx * dx) / varX + (dy * dy) / varY + log(varX * varY))
    }

    /// Computes up to 2 nearest neighboring letter keys weighted by personal 2D anisotropic Gaussian
    /// log-likelihood ratio (`DES-359 §4.2` + Empirical Bayes per-key `(muX, muY, varX, varY)`).
    private func compute2DTouchNeighbors(for primary: KeyCapView, at touchPoint: CGPoint) -> [ChimeTouchNeighbor] {
        guard case .letter(let primaryChar) = primary.spec.kind else { return [] }
        let keyPitchX = max(primary.bounds.width, 24)
        let keyPitchY = max(primary.bounds.height, 36)

        // Normalized offset from calibrated primary key center.
        let primaryCenter = calibratedCenter(
            for: primary,
            key: primaryChar,
            keyPitchX: keyPitchX,
            keyPitchY: keyPitchY
        )
        let pdx = Double((touchPoint.x - primaryCenter.x) / keyPitchX)
        let pdy = Double((touchPoint.y - primaryCenter.y) / keyPitchY)
        let primaryDistSq = pdx * pdx + pdy * pdy

        // Center taps (< 0.37 key pitch from calibrated center) are unambiguous — emit zero neighbor overhead!
        if primaryDistSq < 0.14 {
            return []
        }

        let primaryVar = effectiveVariance(for: primaryChar)
        let primaryNLL = gaussianNLL(dx: pdx, dy: pdy, varX: primaryVar.varX, varY: primaryVar.varY)
        var ranked: [(String, Float)] = []

        // Only apply validNextKeyMask discount when the primary key itself is NOT a valid next Pinyin key
        // (avoids discounting a cross-row neighbor like `l` when the user already tapped valid `m`).
        let primaryIsValidNext: Bool = {
            guard validNextKeyMask != 0,
                  let ascii = primaryChar.utf8.first,
                  ascii >= 97 && ascii <= 122
            else { return true }
            return (validNextKeyMask & (1 << UInt32(ascii - 97))) != 0
        }()

        for cap in keyCaps {
            guard case .letter(let ch) = cap.spec.kind, ch != primaryChar else { continue }
            let neighborCenter = calibratedCenter(
                for: cap,
                key: ch,
                keyPitchX: keyPitchX,
                keyPitchY: keyPitchY
            )
            let dx = Double((touchPoint.x - neighborCenter.x) / keyPitchX)
            let dy = Double((touchPoint.y - neighborCenter.y) / keyPitchY)
            let distSq = dx * dx + dy * dy
            // Restrict to immediate adjacent border keys (<= 1.16 key pitches; never jumps rows like `m -> l`).
            guard distSq <= 1.35 else { continue }
            let neighborVar = effectiveVariance(for: ch)
            let neighborNLL = gaussianNLL(dx: dx, dy: dy, varX: neighborVar.varX, varY: neighborVar.varY)
            var cost = Float(max(0.08, neighborNLL - primaryNLL))
            if !primaryIsValidNext,
               validNextKeyMask != 0,
               let ascii = ch.utf8.first,
               ascii >= 97 && ascii <= 122
            {
                let bit: UInt32 = 1 << UInt32(ascii - 97)
                if (validNextKeyMask & bit) != 0 {
                    cost = max(0.08, cost - 0.20)
                }
            }
            if cost <= 1.65 {
                ranked.append((ch, (cost * 100).rounded() / 100))
            }
        }
        ranked.sort { $0.1 < $1.1 }
        return ranked.prefix(2).map { ChimeTouchNeighbor(key: $0.0, cost: $0.1) }
    }

    private func quickPunctSymbol(from start: CGPoint, to end: CGPoint) -> String {
        let dx = end.x - start.x
        let dy = end.y - start.y
        switch activeKeyboardType {
        case .URL:
            if dy <= -20 && abs(dy) >= abs(dx) { return "/" }
            if dx <= -22 && abs(dx) > abs(dy) { return ".com" }
            if dx >= 22 && abs(dx) > abs(dy) { return ".cn" }
            if dy >= 20 && abs(dy) >= abs(dx) { return ":" }
            return "."
        case .emailAddress:
            if dy <= -20 && abs(dy) >= abs(dx) { return "." }
            if dx <= -22 && abs(dx) > abs(dy) { return ".com" }
            if dx >= 22 && abs(dx) > abs(dy) { return "_" }
            if dy >= 20 && abs(dy) >= abs(dx) { return "-" }
            return "@"
        default:
            let useZh = isChinesePunctuation && !isEnglishMode
            if dy <= -20 && abs(dy) >= abs(dx) {
                return useZh ? "。" : "."
            }
            if dx <= -22 && abs(dx) > abs(dy) {
                return useZh ? "？" : "?"
            }
            if dx >= 22 && abs(dx) > abs(dy) {
                return useZh ? "！" : "!"
            }
            if dy >= 20 && abs(dy) >= abs(dx) {
                return useZh ? "、" : ":"
            }
            return useZh ? "，" : ","
        }
    }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        // Two-thumb rollover: commit any earlier held letter/symbol/punct/space tap immediately
        // when the next thumb lands so fast overlapping typing never stalls or drops keys.
        commitPendingRolloverTouches()

        for touch in touches {
            let pt = touch.location(in: self)
            guard let cap = hitKey(at: pt) else { continue }

            // `123` One-Stroke Flick (`RES-150 Wave 12b`): immediately reveal `.numbers` on
            // touchdown so dragging onto any digit/punctuation and releasing auto-returns to `.letters`.
            if currentPage == .letters, case .switchPage(.numbers, _) = cap.spec.kind {
                currentPage = .numbers
                oneStrokeNumbersTouch = touch
                oneStrokeDraggedOntoSymbol = false
                rebuildKeys(preservingOneStrokeTouch: touch)
                if let originCap = hitKey(at: pt, applyGravity: false) {
                    trackedTouches[touch] = TrackedTouch(initialCap: originCap, cap: originCap, startPoint: pt, lastPoint: pt)
                    highlight(cap: originCap, pressed: true)
                }
                fireKeyFeedback(isAction: true)
                continue
            }

            // Apple-native instant Shift response on touch-down + Shift-drag-to-letter one-stroke.
            if case .shift = cap.spec.kind {
                let now = Date().timeIntervalSinceReferenceDate
                if shiftState == .off {
                    shiftState = .shifted
                    oneStrokeShiftTouch = touch
                    oneStrokeShiftDraggedOntoLetter = false
                } else if shiftState == .shifted && (now - lastShiftTapTime) < 0.35 {
                    shiftState = .capsLock
                    oneStrokeShiftTouch = nil
                    oneStrokeShiftDraggedOntoLetter = false
                } else {
                    shiftState = .off
                    oneStrokeShiftTouch = nil
                    oneStrokeShiftDraggedOntoLetter = false
                }
                lastShiftTapTime = now
                updateDynamicLabels()
                trackedTouches[touch] = TrackedTouch(initialCap: cap, cap: cap, startPoint: pt, lastPoint: pt)
                highlight(cap: cap, pressed: true)
                fireKeyFeedback(isAction: true)
                continue
            }

            trackedTouches[touch] = TrackedTouch(initialCap: cap, cap: cap, startPoint: pt, lastPoint: pt)
            // Update visual highlight and popup on frame 0 before audio/haptic feedback.
            highlight(cap: cap, pressed: true)

            switch cap.spec.kind {
            case .letter, .symbol:
                showPopup(for: cap)
                fireKeyFeedback(isAction: false)
            case .quickPunct:
                showPopup(for: cap, overrideText: quickPunctSymbol(from: pt, to: pt))
                fireKeyFeedback(isAction: false)
            case .backspace:
                fireKeyFeedback(isAction: true)
                backspaceTouch = touch
                backspaceStartedWithPreedit = isComposingPreedit
                backspaceSwipedLeftClear = false
                backspacePreeditBrakeUntil = 0
                markBackspaceInCurrentSequence()
                onBackspaceTap?(false)
                startBackspaceRepeat()
            case .space:
                fireKeyFeedback(isAction: false)
                spaceTrackpadTouch = touch
                startSpaceTrackpadTimer(anchorX: pt.x)
            default:
                fireKeyFeedback(isAction: true)
            }
        }
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches {
            let pt = touch.location(in: self)

            if touch === spaceTrackpadTouch && isSpaceTrackpadActive {
                let deltaX = pt.x - spaceTrackpadAnchorX
                let stepWidth: CGFloat = 9
                let steps = Int(deltaX / stepWidth)
                if steps != 0 {
                    spaceTrackpadAnchorX += CGFloat(steps) * stepWidth
                    onCursorSlide?(steps)
                }
                continue
            }

            guard var entry = trackedTouches[touch], !entry.committedEarly else { continue }
            entry.lastPoint = pt

            if case .space = entry.cap.spec.kind {
                let dx = pt.x - entry.startPoint.x
                let dy = pt.y - entry.startPoint.y
                // Instant horizontal swipe on Spacebar activates cursor trackpad immediately
                // (no 0.30 s wait!), except a crisp right-flick when a ghost continuation awaits.
                let reserveRightGhost = hasPendingGhostContinuation && dx > 0
                if !reserveRightGhost && abs(dx) >= 16 && abs(dx) > abs(dy) * 1.15 {
                    activateSpaceTrackpad(anchorX: pt.x)
                    let steps = dx > 0 ? 1 : -1
                    onCursorSlide?(steps)
                } else if abs(dx) > 12 {
                    cancelSpaceTrackpadTimer()
                }
                trackedTouches[touch] = entry
                continue
            }

            if case .quickPunct = entry.cap.spec.kind {
                let sym = quickPunctSymbol(from: entry.startPoint, to: pt)
                showPopup(for: entry.cap, overrideText: sym)
                trackedTouches[touch] = entry
                continue
            }

            if case .backspace = entry.cap.spec.kind {
                let dx = pt.x - entry.startPoint.x
                let dy = pt.y - entry.startPoint.y
                // Backspace left-swipe fast clear (clears full preedit or last clause with Undo).
                if !backspaceSwipedLeftClear && dx <= -32 && abs(dy) < 38 {
                    backspaceSwipedLeftClear = true
                    stopBackspaceRepeat()
                    fireKeyFeedback(isAction: true)
                    onBackspaceSwipeLeftClear?()
                }
                trackedTouches[touch] = entry
                continue
            }

            // All-row swipe-up digits & symbols (`q..p -> 1..0`, `a..l`/`z..m` -> high-freq symbols)
            // with zero `123` page switching!
            if touch !== oneStrokeNumbersTouch,
               touch !== oneStrokeShiftTouch,
               currentPage == .letters,
               case .letter(let ch) = entry.initialCap.spec.kind,
               let sym = swipeUpSymbol(for: ch)
            {
                let dx = pt.x - entry.startPoint.x
                let dy = pt.y - entry.startPoint.y
                if dy <= -34 && abs(dy) > abs(dx) * 1.2 {
                    if entry.swipedUpDigit != sym {
                        entry.swipedUpDigit = sym
                        if entry.cap !== entry.initialCap {
                            highlight(cap: entry.cap, pressed: false)
                            entry.cap = entry.initialCap
                            highlight(cap: entry.initialCap, pressed: true)
                        }
                        showPopup(for: entry.initialCap, overrideText: sym)
                    }
                    trackedTouches[touch] = entry
                    continue
                } else if entry.swipedUpDigit != nil {
                    entry.swipedUpDigit = nil
                    showPopup(for: entry.cap)
                }
            }

            // Lock-key hysteresis: for normal letter taps, ignore minor thumb roll-off (< 26 pt)
            // so fast typing never accidentally switches to a neighbor key on lift-off!
            if touch !== oneStrokeNumbersTouch,
               touch !== oneStrokeShiftTouch,
               case .letter = entry.initialCap.spec.kind,
               entry.cap === entry.initialCap
            {
                let moveDX = pt.x - entry.startPoint.x
                let moveDY = pt.y - entry.startPoint.y
                if (moveDX * moveDX + moveDY * moveDY) < (Self.letterSlideUnlockDistance * Self.letterSlideUnlockDistance) {
                    trackedTouches[touch] = entry
                    continue
                }
            }

            if let hovered = hitKey(at: pt, applyGravity: false), hovered !== entry.cap {
                highlight(cap: entry.cap, pressed: false)
                entry.cap = hovered
                entry.swipedUpDigit = nil
                highlight(cap: hovered, pressed: true)
                switch hovered.spec.kind {
                case .letter:
                    if touch === oneStrokeShiftTouch {
                        oneStrokeShiftDraggedOntoLetter = true
                    }
                    showPopup(for: hovered)
                case .symbol:
                    if touch === oneStrokeNumbersTouch {
                        oneStrokeDraggedOntoSymbol = true
                    }
                    showPopup(for: hovered)
                default:
                    if touch === oneStrokeNumbersTouch {
                        oneStrokeDraggedOntoSymbol = false
                    }
                    if touch === oneStrokeShiftTouch {
                        oneStrokeShiftDraggedOntoLetter = false
                    }
                    hidePopupImmediately()
                }
            }
            trackedTouches[touch] = entry
        }
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches {
            let pt = touch.location(in: self)
            let wasSpaceTrackpad = (touch === spaceTrackpadTouch && isSpaceTrackpadActive)
            let wasOneStrokeNumbers = (touch === oneStrokeNumbersTouch)
            let wasOneStrokeShift = (touch === oneStrokeShiftTouch)

            if touch === backspaceTouch {
                stopBackspaceRepeat()
                backspaceTouch = nil
            }
            if touch === spaceTrackpadTouch {
                cancelSpaceTrackpadTimer()
                if isSpaceTrackpadActive {
                    isSpaceTrackpadActive = false
                    updateDynamicLabels()
                }
                spaceTrackpadTouch = nil
            }
            if wasOneStrokeNumbers {
                oneStrokeNumbersTouch = nil
            }
            if wasOneStrokeShift {
                oneStrokeShiftTouch = nil
            }

            guard let entry = trackedTouches.removeValue(forKey: touch) else { continue }
            if !entry.committedEarly {
                unhighlightIfUnused(cap: entry.cap)
                if wasOneStrokeNumbers {
                    if oneStrokeDraggedOntoSymbol, case .symbol(let sym) = entry.cap.spec.kind {
                        oneStrokeDraggedOntoSymbol = false
                        onSymbolTap?(sym)
                        currentPage = .letters
                        rebuildKeys()
                    } else {
                        oneStrokeDraggedOntoSymbol = false
                        // Plain tap on `123` stays on `.numbers` as expected.
                    }
                    continue
                }
                if wasOneStrokeShift {
                    let dragged = oneStrokeShiftDraggedOntoLetter
                    oneStrokeShiftDraggedOntoLetter = false
                    if dragged, case .letter = entry.cap.spec.kind {
                        commitKey(cap: entry.cap, at: pt)
                    }
                    // Plain tap on `Shift` already toggled `.shifted` on touchesBegan.
                    continue
                }
                if !wasSpaceTrackpad {
                    if let digit = entry.swipedUpDigit {
                        onSymbolTap?(digit)
                    } else if case .quickPunct = entry.cap.spec.kind {
                        let sym = quickPunctSymbol(from: entry.startPoint, to: pt)
                        onSymbolTap?(sym)
                    } else if case .space = entry.cap.spec.kind,
                              hasPendingGhostContinuation,
                              (pt.x - entry.startPoint.x) >= 26,
                              abs(pt.y - entry.startPoint.y) < 34
                    {
                        fireKeyFeedback(isAction: true)
                        onSpaceSwipeRight?()
                    } else {
                        // Use initial touchdown point for 2D spatial error modeling when key stayed locked
                        // (avoids thumb lift-off roll skewing Gaussian neighbor costs).
                        let samplePoint = (entry.cap === entry.initialCap) ? entry.startPoint : pt
                        commitKey(cap: entry.cap, at: samplePoint)
                    }
                }
            }
        }
        if trackedTouches.isEmpty {
            scheduleHidePopup()
        }
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches {
            if touch === backspaceTouch {
                stopBackspaceRepeat()
                backspaceTouch = nil
            }
            if touch === spaceTrackpadTouch {
                cancelSpaceTrackpadTimer()
                if isSpaceTrackpadActive {
                    isSpaceTrackpadActive = false
                    updateDynamicLabels()
                }
                spaceTrackpadTouch = nil
            }
            if touch === oneStrokeNumbersTouch {
                oneStrokeNumbersTouch = nil
                oneStrokeDraggedOntoSymbol = false
            }
            if touch === oneStrokeShiftTouch {
                oneStrokeShiftTouch = nil
                oneStrokeShiftDraggedOntoLetter = false
            }
            if let entry = trackedTouches.removeValue(forKey: touch) {
                unhighlightIfUnused(cap: entry.cap)
            }
        }
        if trackedTouches.isEmpty {
            hidePopupImmediately()
        }
    }

    private func commitPendingRolloverTouches() {
        guard !trackedTouches.isEmpty else { return }
        let keys = Array(trackedTouches.keys)
        for touch in keys {
            guard var entry = trackedTouches[touch], !entry.committedEarly else { continue }
            switch entry.cap.spec.kind {
            case .letter, .symbol:
                entry.committedEarly = true
                trackedTouches[touch] = entry
                unhighlightIfUnused(cap: entry.cap)
                if let digit = entry.swipedUpDigit {
                    onSymbolTap?(digit)
                } else {
                    let samplePoint = (entry.cap === entry.initialCap) ? entry.startPoint : entry.lastPoint
                    commitKey(cap: entry.cap, at: samplePoint)
                }
            case .quickPunct:
                entry.committedEarly = true
                trackedTouches[touch] = entry
                unhighlightIfUnused(cap: entry.cap)
                let sym = quickPunctSymbol(from: entry.startPoint, to: entry.lastPoint)
                onSymbolTap?(sym)
            case .space:
                if !isSpaceTrackpadActive {
                    cancelSpaceTrackpadTimer()
                    spaceTrackpadTouch = nil
                    entry.committedEarly = true
                    trackedTouches[touch] = entry
                    unhighlightIfUnused(cap: entry.cap)
                    commitKey(cap: entry.cap, at: entry.lastPoint)
                }
            default:
                break
            }
        }
    }

    private func commitKey(cap: KeyCapView, at pt: CGPoint) {
        switch cap.spec.kind {
        case .letter(let ch):
            let shifted = shiftState != .off
            let emitChar = shifted ? ch.uppercased() : ch
            if let ascii = emitChar.utf8.first {
                if !shifted && !sequenceHadBackspace {
                    let keyPitchX = max(cap.bounds.width, 24)
                    let keyPitchY = max(cap.bounds.height, 36)
                    let rawDX = Double((pt.x - cap.center.x) / keyPitchX)
                    let rawDY = Double((pt.y - cap.center.y) / keyPitchY)
                    if abs(rawDX) <= 0.65 && abs(rawDY) <= 0.65 {
                        pendingTouchSamples.append(
                            PendingTouchSample(key: ch, normDX: rawDX, normDY: rawDY)
                        )
                    }
                }
                let neighbors = shifted ? [] : compute2DTouchNeighbors(for: cap, at: pt)
                onLetterTap?(ascii, shifted, neighbors)
            }
            if shiftState == .shifted {
                shiftState = .off
                updateDynamicLabels()
            }
        case .symbol(let s):
            onSymbolTap?(s)
        case .quickPunct:
            onSymbolTap?((isChinesePunctuation && !isEnglishMode) ? "，" : ",")
        case .shift:
            // Shift state already toggled immediately on touchesBegan for zero-latency feel.
            break
        case .backspace:
            // Initial delete already fired on touchesBegan.
            break
        case .switchPage(let page, _):
            currentPage = page
            rebuildKeys()
        case .globe:
            onGlobeTap?()
        case .toggleChineseEnglish:
            onToggleChineseEnglish?()
        case .space:
            onSpaceTap?()
        case .returnKey:
            onReturnTap?()
        }
    }

    private func unhighlightIfUnused(cap: KeyCapView) {
        let stillHeld = trackedTouches.values.contains { !$0.committedEarly && $0.cap === cap }
        if !stillHeld {
            highlight(cap: cap, pressed: false)
        }
    }

    private func highlight(cap: KeyCapView, pressed: Bool) {
        if case .returnKey = cap.spec.kind {
            if isPrimaryReturnAction && !isComposingPreedit {
                cap.backgroundColor = pressed ? UIColor.systemBlue.withAlphaComponent(0.72) : .systemBlue
            } else {
                cap.backgroundColor = pressed ? pressedBg : normalActionBg
            }
        } else {
            cap.backgroundColor = pressed ? pressedBg : baseBackgroundColor(for: cap)
        }
    }

    private func showPopup(for cap: KeyCapView, overrideText: String? = nil) {
        popupHideWorkItem?.cancel()
        popupHideWorkItem = nil
        popupBubble.text = overrideText ?? cap.label.text
        let w = max(cap.bounds.width * 1.55, 50)
        let h = max(cap.bounds.height * 1.28, 54)
        let x = min(max(2, cap.center.x - w * 0.5), bounds.width - w - 2)
        let y = cap.frame.minY - h - 5
        popupContainer.frame = CGRect(x: x, y: y, width: w, height: h)
        popupBubble.frame = popupContainer.bounds
        popupContainer.layer.shadowPath = UIBezierPath(roundedRect: popupContainer.bounds, cornerRadius: 10).cgPath
        popupContainer.isHidden = false
    }

    /// Brief 45 ms post-lift dwell matching Apple's native iOS keyboard so rapid taps remain
    /// visibly crisp and confirmed instead of vanishing in 1 frame.
    private func scheduleHidePopup() {
        popupHideWorkItem?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.popupContainer.isHidden = true
            self?.popupHideWorkItem = nil
        }
        popupHideWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(45), execute: work)
    }

    private func hidePopupImmediately() {
        popupHideWorkItem?.cancel()
        popupHideWorkItem = nil
        popupContainer.isHidden = true
    }

    private func fireKeyFeedback(isAction: Bool) {
        UIDevice.current.playInputClick()
        guard hapticsEnabled else { return }
        impactGenerator.impactOccurred(intensity: isAction ? 0.44 : 0.34)
        impactGenerator.prepare()
    }

    private func startBackspaceRepeat() {
        stopBackspaceRepeat()
        backspaceTickCount = 0
        backspaceTimer = Timer.scheduledTimer(withTimeInterval: 0.34, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.backspaceTimer = Timer.scheduledTimer(withTimeInterval: 0.075, repeats: true) { [weak self] _ in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        // Preedit-empty brake (280 ms): once held Backspace finishes clearing the
                        // active Pinyin buffer, pause briefly so committed Chinese characters right
                        // before it are never accidentally swallowed.
                        if self.backspaceStartedWithPreedit && !self.isComposingPreedit {
                            let now = CACurrentMediaTime()
                            if self.backspacePreeditBrakeUntil == 0 {
                                self.backspacePreeditBrakeUntil = now + 0.28
                                return
                            }
                            if now < self.backspacePreeditBrakeUntil {
                                return
                            }
                            self.backspaceStartedWithPreedit = false
                            self.backspaceTickCount = 0
                        }
                        self.backspaceTickCount += 1
                        let wordDelete = !self.isComposingPreedit && self.backspaceTickCount > 10
                        self.fireKeyFeedback(isAction: false)
                        self.onBackspaceTap?(wordDelete)
                    }
                }
            }
        }
    }

    private func stopBackspaceRepeat() {
        backspaceTimer?.invalidate()
        backspaceTimer = nil
        backspaceTickCount = 0
    }

    private func activateSpaceTrackpad(anchorX: CGFloat) {
        cancelSpaceTrackpadTimer()
        guard !isSpaceTrackpadActive else { return }
        spaceTrackpadAnchorX = anchorX
        isSpaceTrackpadActive = true
        fireKeyFeedback(isAction: true)
        updateDynamicLabels()
    }

    private func startSpaceTrackpadTimer(anchorX: CGFloat) {
        cancelSpaceTrackpadTimer()
        spaceTrackpadAnchorX = anchorX
        spaceTrackpadTimer = Timer.scheduledTimer(withTimeInterval: 0.24, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.activateSpaceTrackpad(anchorX: anchorX)
            }
        }
    }

    private func cancelSpaceTrackpadTimer() {
        spaceTrackpadTimer?.invalidate()
        spaceTrackpadTimer = nil
    }
}
