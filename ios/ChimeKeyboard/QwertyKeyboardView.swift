import UIKit

/// Pure UIKit 26-key QWERTY + Number (`123`) + Symbol (`#+=`) keyboard view with:
/// - 2D touchscreen `(dx, dy)` Gaussian neighbor calculation (`DES-359 §4.2`)
/// - Spacebar long-press trackpad cursor sliding
/// - Long-press Backspace repeat + accelerated word deletion
/// - Light haptic feedback & automatic light/dark trait adaptation
@MainActor
final class QwertyKeyboardView: UIView {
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
    var onGlobeTap: (() -> Void)?
    var onToggleChineseEnglish: (() -> Void)?
    var onCursorSlide: ((_ characterOffset: Int) -> Void)?

    var hasPendingGhostContinuation: Bool = false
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
            layer.cornerRadius = 6
            layer.shadowColor = UIColor.black.cgColor
            layer.shadowOffset = CGSize(width: 0, height: 1)
            layer.shadowRadius = 0
            layer.shadowOpacity = 0.28
            isUserInteractionEnabled = false

            label.textAlignment = .center
            label.adjustsFontSizeToFitWidth = true
            label.minimumScaleFactor = 0.72
            addSubview(label)

            subLabel.textAlignment = .right
            subLabel.font = .systemFont(ofSize: 8.5, weight: .regular)
            subLabel.adjustsFontSizeToFitWidth = true
            subLabel.minimumScaleFactor = 0.62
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
            layer.shadowPath = UIBezierPath(roundedRect: bounds, cornerRadius: 6).cgPath
            if subLabel.isHidden {
                label.frame = bounds.insetBy(dx: 2, dy: 2)
            } else {
                subLabel.frame = CGRect(x: 3, y: 2.5, width: max(0, bounds.width - 7), height: 11)
                label.frame = CGRect(x: 2, y: 9, width: max(0, bounds.width - 4), height: max(0, bounds.height - 11))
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

    // Key pop-up preview bubble
    private let popupBubble = UILabel()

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
    /// Deliberate slide distance required before a held letter key switches to a hovered neighbor.
    /// Prevents fast thumb roll-off during lift from accidentally triggering an adjacent key.
    private static let letterSlideUnlockDistance: CGFloat = 26
    private var trackedTouches: [UITouch: TrackedTouch] = [:]
    private weak var spaceTrackpadTouch: UITouch?
    private weak var backspaceTouch: UITouch?
    /// Tracks a `123` one-stroke press-drag-release gesture so releasing on any symbol/digit
    /// inserts it and immediately snaps back to `.letters` (`RES-150 Wave 12b`).
    private weak var oneStrokeNumbersTouch: UITouch?
    private var oneStrokeDraggedOntoSymbol: Bool = false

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
        popupBubble.textAlignment = .center
        popupBubble.font = .systemFont(ofSize: 28, weight: .regular)
        popupBubble.layer.cornerRadius = 8
        popupBubble.layer.masksToBounds = true
        popupBubble.layer.borderWidth = 0.5
        popupBubble.isHidden = true
        popupBubble.isUserInteractionEnabled = false
        addSubview(popupBubble)
    }

    private func buildRowSpecs() -> [[KeySpec]] {
        let bottomRow: [KeySpec] = {
            var row: [KeySpec] = []
            switch currentPage {
            case .letters:
                row.append(KeySpec(label: "123", kind: .switchPage(.numbers, "123"), widthWeight: 1.35))
            case .numbers, .symbols:
                row.append(KeySpec(label: "ABC", kind: .switchPage(.letters, "ABC"), widthWeight: 1.35))
            }
            if needsGlobeKey {
                row.append(KeySpec(label: "", kind: .globe, widthWeight: 1.10))
            }
            row.append(KeySpec(label: isEnglishMode ? "中" : "En", kind: .toggleChineseEnglish, widthWeight: 1.10))
            if currentPage == .letters {
                row.append(KeySpec(label: isEnglishMode ? "space" : "空格", kind: .space, widthWeight: needsGlobeKey ? 3.55 : 4.65))
                row.append(KeySpec(label: (isChinesePunctuation && !isEnglishMode) ? "，" : ",", kind: .quickPunct, widthWeight: 1.05))
            } else {
                row.append(KeySpec(label: isEnglishMode ? "space" : "空格", kind: .space, widthWeight: needsGlobeKey ? 4.60 : 5.70))
            }
            row.append(KeySpec(label: returnKeyTitle, kind: .returnKey, widthWeight: 1.85))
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
            let r0 = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"].map {
                KeySpec(label: $0, kind: .symbol($0), widthWeight: 1.0)
            }
            let r1Chars = isChinesePunctuation
                ? ["-", "/", "：", "；", "（", "）", "¥", "@", "“", "”"]
                : ["-", "/", ":", ";", "(", ")", "$", "&", "@", "\""]
            let r1 = r1Chars.map { KeySpec(label: $0, kind: .symbol($0), widthWeight: 1.0) }
            let r2Chars = isChinesePunctuation
                ? ["。", "，", "、", "？", "！", "…"]
                : [".", ",", "?", "!", "'", "\""]
            var r2: [KeySpec] = [KeySpec(label: "#+=", kind: .switchPage(.symbols, "#+="), widthWeight: 1.5)]
            r2.append(contentsOf: r2Chars.map { KeySpec(label: $0, kind: .symbol($0), widthWeight: 1.15) })
            r2.append(KeySpec(label: "", kind: .backspace, widthWeight: 1.5))
            return [r0, r1, r2, bottomRow]

        case .symbols:
            let r0 = ["[", "]", "{", "}", "#", "%", "^", "*", "+", "="].map {
                KeySpec(label: $0, kind: .symbol($0), widthWeight: 1.0)
            }
            let r1 = ["_", "\\", "|", "~", "<", ">", "€", "£", "•", "·"].map {
                KeySpec(label: $0, kind: .symbol($0), widthWeight: 1.0)
            }
            let r2Chars = ["「", "」", "《", "》", "【", "】"]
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
        }
        spaceTrackpadTouch = nil
        backspaceTouch = nil
        hidePopup()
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
        bringSubviewToFront(popupBubble)
        applyTheme()
        updateDynamicLabels()
        setNeedsLayout()
        if preservingOneStrokeTouch != nil {
            layoutIfNeeded()
        }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let hPad: CGFloat = 3
        let vPad: CGFloat = 6
        let keyGapX: CGFloat = 5
        let keyGapY: CGFloat = 10
        let rows = rowSpecs.count
        guard rows > 0, bounds.width > 0, bounds.height > 0 else { return }

        let usableHeight = bounds.height - vPad * 2 - keyGapY * CGFloat(rows - 1)
        let rowHeight = max(36, usableHeight / CGFloat(rows))

        var capIndex = 0
        for (rIdx, row) in rowSpecs.enumerated() {
            let totalWeight = row.reduce(CGFloat(0)) { $0 + $1.widthWeight }
            // Row 1 on QWERTY (9 keys: A..L) gets classic centered half-key side inset.
            let isQwertyHomeRow = currentPage == .letters && rIdx == 1
            let extraSideInset: CGFloat = isQwertyHomeRow ? (bounds.width * 0.048) : 0
            let rowLeft = hPad + extraSideInset
            let rowWidth = bounds.width - (hPad + extraSideInset) * 2
            let totalGaps = keyGapX * CGFloat(max(0, row.count - 1))
            let unitWidth = (rowWidth - totalGaps) / max(1, totalWeight)
            let y = vPad + CGFloat(rIdx) * (rowHeight + keyGapY)

            var x = rowLeft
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
        normalActionBg = isDark ? UIColor(white: 0.23, alpha: 1.0) : UIColor(red: 0.70, green: 0.73, blue: 0.78, alpha: 1.0)
        pressedBg = isDark ? UIColor(white: 0.50, alpha: 1.0) : UIColor(white: 0.84, alpha: 1.0)
        let fg: UIColor = isDark ? .white : .label

        popupBubble.backgroundColor = normalLetterBg
        popupBubble.textColor = fg
        popupBubble.layer.borderColor = (isDark ? UIColor.white : UIColor.black).withAlphaComponent(0.16).cgColor

        let subFg: UIColor = isDark ? UIColor.white.withAlphaComponent(0.48) : UIColor.secondaryLabel.withAlphaComponent(0.75)
        for cap in keyCaps {
            cap.backgroundColor = baseBackgroundColor(for: cap)
            cap.subLabel.textColor = subFg
            switch cap.spec.kind {
            case .returnKey:
                let returnFg: UIColor = isPrimaryReturnAction ? .white : fg
                cap.label.textColor = returnFg
                cap.iconView.tintColor = returnFg
            case .shift:
                cap.iconView.tintColor = (shiftState == .off) ? fg : (isDark ? .white : .black)
            default:
                cap.label.textColor = fg
                cap.iconView.tintColor = fg
            }
        }
    }

    private func updateDynamicLabels() {
        let iconCfg = UIImage.SymbolConfiguration(pointSize: 17, weight: .medium)
        let showShuangpinHints = currentPage == .letters && !isEnglishMode && shuangpinScheme != .full
        let showTopRowNumbers = currentPage == .letters && swipeUpNumbersEnabled && !showShuangpinHints
        for cap in keyCaps {
            cap.subLabel.text = nil
            cap.subLabel.isHidden = true
            switch cap.spec.kind {
            case .letter(let ch):
                cap.iconView.image = nil
                cap.label.text = (shiftState == .off) ? ch : ch.uppercased()
                cap.label.font = .systemFont(ofSize: showShuangpinHints ? 20 : 22.5, weight: .regular)
                if showShuangpinHints, let hint = Self.shuangpinSubLabel(for: ch, scheme: shuangpinScheme) {
                    cap.subLabel.text = hint
                    cap.subLabel.isHidden = false
                } else if showTopRowNumbers, let digit = Self.topRowSwipeDigits[ch] {
                    cap.subLabel.text = digit
                    cap.subLabel.isHidden = false
                }
                cap.setNeedsLayout()
            case .symbol(let s):
                cap.iconView.image = nil
                cap.label.text = s
                cap.label.font = .systemFont(ofSize: 20, weight: .regular)
            case .quickPunct:
                let useZh = isChinesePunctuation && !isEnglishMode
                cap.iconView.image = nil
                cap.label.text = useZh ? "，" : ","
                cap.label.font = .systemFont(ofSize: 21, weight: .medium)
                cap.subLabel.text = useZh ? "。" : "."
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
                cap.label.font = .systemFont(ofSize: 15, weight: .medium)
            case .space:
                cap.iconView.image = nil
                cap.label.text = isSpaceTrackpadActive
                    ? "◀ 滑动移动光标 ▶"
                    : (isEnglishMode ? "space" : "空格")
                cap.label.font = .systemFont(ofSize: 15, weight: .regular)
            case .returnKey:
                cap.iconView.image = nil
                cap.label.text = returnKeyTitle
                cap.label.font = .systemFont(ofSize: 15, weight: .semibold)
            case .switchPage(_, let title):
                cap.iconView.image = nil
                cap.label.text = title
                cap.label.font = .systemFont(ofSize: 15, weight: .medium)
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

    private func hitKey(at point: CGPoint, applyGravity: Bool = true) -> KeyCapView? {
        // 1. Direct hit inside a key's confident inner core always wins deterministically.
        if let direct = keyCaps.first(where: { $0.frame.contains(point) }) {
            let core = direct.frame.insetBy(
                dx: direct.bounds.width * 0.22,
                dy: direct.bounds.height * 0.20
            )
            if !applyGravity || validNextKeyMask == 0 || core.contains(point) {
                return direct
            }
            if case .letter(let ch) = direct.spec.kind, !isValidNextLetter(ch) {
                // Touch landed on the edge of an invalid next letter: check if a phonotactically
                // valid adjacent letter is within subtle Apple-style dynamic gravity range!
                if let gravityHit = nearestKeyWithGravity(at: point, maxRadius: 46) {
                    return gravityHit
                }
            }
            return direct
        }
        // 2. Inter-key gutter tap: choose nearest key with gentle validNextKeyMask gravity.
        return nearestKeyWithGravity(at: point, maxRadius: 64)
    }

    private func nearestKeyWithGravity(at point: CGPoint, maxRadius: CGFloat) -> KeyCapView? {
        var best: KeyCapView?
        var bestNLL = Double.greatestFiniteMagnitude
        let maxDistSq = maxRadius * maxRadius

        for cap in keyCaps {
            let pitchX = max(cap.bounds.width, 24)
            let pitchY = max(cap.bounds.height, 36)
            let center: CGPoint
            let varXY: (varX: Double, varY: Double)
            if case .letter(let ch) = cap.spec.kind {
                center = calibratedCenter(for: cap, key: ch, keyPitchX: pitchX, keyPitchY: pitchY)
                varXY = effectiveVariance(for: ch)
            } else {
                center = cap.center
                varXY = (Self.priorTouchVariance, Self.priorTouchVariance)
            }
            let rawDX = point.x - center.x
            let rawDY = point.y - center.y
            let rawDistSq = rawDX * rawDX + rawDY * rawDY
            guard rawDistSq <= maxDistSq else { continue }

            let normDX = Double(rawDX / pitchX)
            let normDY = Double(rawDY / pitchY)
            // Bayesian MAP score: negative log-likelihood minus phonotactic prior bonus.
            var score = gaussianNLL(dx: normDX, dy: normDY, varX: varXY.varX, varY: varXY.varY)
            if case .letter(let ch) = cap.spec.kind, isValidNextLetter(ch) {
                score -= 0.35
            }
            if score < bestNLL {
                bestNLL = score
                best = cap
            }
        }
        return best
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

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        // Two-thumb rollover: commit any earlier held letter/symbol/space tap immediately when
        // the next thumb lands so fast overlapping typing never stalls or drops keys.
        commitPendingRolloverTouches()

        for touch in touches {
            let pt = touch.location(in: self)
            guard let cap = hitKey(at: pt) else { continue }

            // `123` One-Stroke Flick (`RES-150 Wave 12b`): immediately reveal `.numbers` on
            // touchdown so dragging onto any digit/punctuation and releasing auto-returns to `.letters`.
            if currentPage == .letters, case .switchPage(.numbers, _) = cap.spec.kind {
                fireHaptic()
                currentPage = .numbers
                oneStrokeNumbersTouch = touch
                oneStrokeDraggedOntoSymbol = false
                rebuildKeys(preservingOneStrokeTouch: touch)
                if let originCap = hitKey(at: pt, applyGravity: false) {
                    trackedTouches[touch] = TrackedTouch(initialCap: originCap, cap: originCap, startPoint: pt, lastPoint: pt)
                    highlight(cap: originCap, pressed: true)
                }
                continue
            }

            trackedTouches[touch] = TrackedTouch(initialCap: cap, cap: cap, startPoint: pt, lastPoint: pt)
            highlight(cap: cap, pressed: true)
            fireHaptic()

            switch cap.spec.kind {
            case .letter, .symbol:
                showPopup(for: cap)
            case .quickPunct:
                showPopup(for: cap, overrideText: quickPunctSymbol(from: pt, to: pt))
            case .backspace:
                backspaceTouch = touch
                markBackspaceInCurrentSequence()
                onBackspaceTap?(false)
                startBackspaceRepeat()
            case .space:
                spaceTrackpadTouch = touch
                startSpaceTrackpadTimer(anchorX: pt.x)
            default:
                break
            }
        }
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches {
            let pt = touch.location(in: self)

            if touch === spaceTrackpadTouch && isSpaceTrackpadActive {
                let deltaX = pt.x - spaceTrackpadAnchorX
                let stepWidth: CGFloat = 10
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
                if abs(pt.x - entry.startPoint.x) > 12 {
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
                trackedTouches[touch] = entry
                continue
            }

            // Top-row swipe-up numbers (`q..p` -> `1..0`) with zero `123` page switching!
            if touch !== oneStrokeNumbersTouch,
               swipeUpNumbersEnabled,
               currentPage == .letters,
               case .letter(let ch) = entry.initialCap.spec.kind,
               let digit = Self.topRowSwipeDigits[ch]
            {
                let dx = pt.x - entry.startPoint.x
                let dy = pt.y - entry.startPoint.y
                if dy <= -22 && abs(dy) > abs(dx) * 1.15 {
                    if entry.swipedUpDigit != digit {
                        entry.swipedUpDigit = digit
                        if entry.cap !== entry.initialCap {
                            highlight(cap: entry.cap, pressed: false)
                            entry.cap = entry.initialCap
                            highlight(cap: entry.initialCap, pressed: true)
                        }
                        showPopup(for: entry.initialCap, overrideText: digit)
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
                case .letter, .symbol:
                    if touch === oneStrokeNumbersTouch {
                        oneStrokeDraggedOntoSymbol = true
                    }
                    showPopup(for: hovered)
                default:
                    if touch === oneStrokeNumbersTouch {
                        oneStrokeDraggedOntoSymbol = false
                    }
                    hidePopup()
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
                        fireHaptic()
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
            hidePopup()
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
            if let entry = trackedTouches.removeValue(forKey: touch) {
                unhighlightIfUnused(cap: entry.cap)
            }
        }
        if trackedTouches.isEmpty {
            hidePopup()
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
            let now = Date().timeIntervalSinceReferenceDate
            if shiftState == .shifted && (now - lastShiftTapTime) < 0.35 {
                shiftState = .capsLock
            } else if shiftState == .off {
                shiftState = .shifted
            } else {
                shiftState = .off
            }
            lastShiftTapTime = now
            updateDynamicLabels()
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
            if isPrimaryReturnAction {
                cap.backgroundColor = pressed ? UIColor.systemBlue.withAlphaComponent(0.72) : .systemBlue
            } else {
                cap.backgroundColor = pressed ? pressedBg : normalActionBg
            }
        } else {
            cap.backgroundColor = pressed ? pressedBg : baseBackgroundColor(for: cap)
        }
    }

    private func showPopup(for cap: KeyCapView, overrideText: String? = nil) {
        popupBubble.text = overrideText ?? cap.label.text
        let w = max(cap.bounds.width * 1.45, 44)
        let h = cap.bounds.height * 1.22
        let x = min(max(2, cap.center.x - w * 0.5), bounds.width - w - 2)
        let y = cap.frame.minY - h - 4
        popupBubble.frame = CGRect(x: x, y: y, width: w, height: h)
        popupBubble.isHidden = false
    }

    private func hidePopup() {
        popupBubble.isHidden = true
    }

    private func fireHaptic() {
        guard hapticsEnabled else { return }
        impactGenerator.impactOccurred(intensity: 0.42)
        impactGenerator.prepare()
    }

    private func startBackspaceRepeat() {
        stopBackspaceRepeat()
        backspaceTickCount = 0
        backspaceTimer = Timer.scheduledTimer(withTimeInterval: 0.36, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.backspaceTimer = Timer.scheduledTimer(withTimeInterval: 0.085, repeats: true) { [weak self] _ in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.backspaceTickCount += 1
                        let wordDelete = self.backspaceTickCount > 10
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

    private func startSpaceTrackpadTimer(anchorX: CGFloat) {
        cancelSpaceTrackpadTimer()
        spaceTrackpadAnchorX = anchorX
        spaceTrackpadTimer = Timer.scheduledTimer(withTimeInterval: 0.30, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isSpaceTrackpadActive = true
                self.fireHaptic()
                self.updateDynamicLabels()
            }
        }
    }

    private func cancelSpaceTrackpadTimer() {
        spaceTrackpadTimer?.invalidate()
        spaceTrackpadTimer = nil
    }
}
