import AppKit
import QuartzCore

/// Animated 9-bar realtime microphone waveform view for the offline voice dictation HUD.
@MainActor
private final class VoiceWaveformView: NSView {
    private static let barCount = 9
    private static let barWeights: [CGFloat] = [0.38, 0.64, 0.90, 1.0, 0.82, 0.96, 0.72, 0.52, 0.34]
    private var barLayers: [CALayer] = []
    private var phase: CGFloat = 0
    private var smoothedLevel: CGFloat = 0

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        for _ in 0..<Self.barCount {
            let bar = CALayer()
            bar.cornerRadius = 1.25
            bar.backgroundColor = NSColor.systemRed.withAlphaComponent(0.88).cgColor
            layer?.addSublayer(bar)
            barLayers.append(bar)
        }
        layoutBars(listening: true)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override var intrinsicContentSize: NSSize {
        NSSize(width: 44, height: 18)
    }

    func update(level: Float, listening: Bool) {
        let target = listening ? CGFloat(max(0, min(1, level))) : 0
        // Fast attack, smooth decay so speech syllables feel crisp and organic.
        if target > smoothedLevel {
            smoothedLevel = smoothedLevel * 0.35 + target * 0.65
        } else {
            smoothedLevel = smoothedLevel * 0.72 + target * 0.28
        }
        phase += listening ? 0.55 : 0.22
        layoutBars(listening: listening)
    }

    override func layout() {
        super.layout()
        layoutBars(listening: true)
    }

    private func layoutBars(listening: Bool) {
        let h = bounds.height > 0 ? bounds.height : 18
        let barW: CGFloat = 2.5
        let gap: CGFloat = 2.5
        let totalW = CGFloat(Self.barCount) * barW + CGFloat(Self.barCount - 1) * gap
        let startX = max(0, (bounds.width - totalW) * 0.5)
        let color = (listening
            ? NSColor.systemRed.withAlphaComponent(0.88)
            : NSColor.systemOrange.withAlphaComponent(0.82)
        ).cgColor

        CATransaction.begin()
        CATransaction.setAnimationDuration(0.065)
        for idx in 0..<barLayers.count {
            let weight = Self.barWeights[idx]
            let wave = listening
                ? (0.5 + 0.5 * sin(phase + CGFloat(idx) * 0.78))
                : 0.25
            let energy = listening
                ? max(0.14, min(1.0, smoothedLevel * 1.15 * weight + (0.08 + smoothedLevel * 0.28) * wave))
                : 0.22
            let barH = max(3.5, min(h - 2, (h - 2) * energy))
            let x = startX + CGFloat(idx) * (barW + gap)
            let y = (h - barH) * 0.5
            barLayers[idx].frame = CGRect(x: x, y: y, width: barW, height: barH)
            barLayers[idx].backgroundColor = color
        }
        CATransaction.commit()
    }
}

/// Subtle rounded keycap pill used in the HUD header (e.g. `松开 右 ⌥` / `Esc`).
@MainActor
private final class KeycapPillView: NSView {
    private let label = NSTextField(labelWithString: "")

    init() {
        super.init(frame: .zero)
        wantsLayer = true
        layer?.cornerRadius = 5.5
        layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.065).cgColor
        layer?.borderWidth = 0.5
        layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.09).cgColor

        label.font = NSFont.systemFont(ofSize: 10.5, weight: .medium)
        label.textColor = .secondaryLabelColor
        label.translatesAutoresizingMaskIntoConstraints = false
        addSubview(label)
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 6),
            label.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -6),
            label.topAnchor.constraint(equalTo: topAnchor, constant: 2.5),
            label.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -2.5)
        ])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    var text: String {
        get { label.stringValue }
        set { label.stringValue = newValue }
    }
}

/// Non-activating translucent HUD anchored near the text caret during offline voice dictation.
///
/// Supports unbounded long-form dictation via an auto-scrolling viewport with a subtle top fade
/// gradient so the latest spoken words are always crisp and visible without clipping.
@MainActor
public final class VoiceInputPanel: NSPanel {
    public static let shared = VoiceInputPanel()

    private static let compactWidth: CGFloat = 310
    private static let expandedWidth: CGFloat = 468
    private static let maxTranscriptHeight: CGFloat = 196
    private static let horizontalInset: CGFloat = 14
    private static let verticalInset: CGFloat = 11

    private let vibrancy = NSVisualEffectView()
    private let dotContainer = NSView()
    private let dotHalo = NSView()
    private let dotCore = NSView()
    private let waveform = VoiceWaveformView()
    private let statusLabel = NSTextField(labelWithString: "")
    private let timerLabel = NSTextField(labelWithString: "")
    private let charCountLabel = NSTextField(labelWithString: "")
    private let hotkeyPill = KeycapPillView()
    private let escPill = KeycapPillView()

    private let divider = NSView()
    private let transcriptMaskHost = NSView()
    private let scrollView = NSScrollView()
    private let textView = NSTextView()
    private let fadeMaskLayer = CAGradientLayer()

    private var transcriptHeightConstraint: NSLayoutConstraint?
    private var flashDismissTask: Task<Void, Never>?
    private var anchorCaret: NSRect?
    private var preferBelowCaret = true
    private var lastRenderedText = ""
    private var isOverflowing = false

    private init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: Self.compactWidth, height: 46),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        level = .popUpMenu
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        setupContentView()
    }

    override public var canBecomeKey: Bool { false }
    override public var canBecomeMain: Bool { false }

    private func setupContentView() {
        vibrancy.material = .popover
        vibrancy.blendingMode = .behindWindow
        vibrancy.state = .active
        vibrancy.wantsLayer = true
        vibrancy.layer?.cornerRadius = 14.0
        vibrancy.layer?.masksToBounds = true
        vibrancy.layer?.borderWidth = 0.5
        vibrancy.layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.14).cgColor

        // Pulsing status dot with soft translucent halo.
        dotContainer.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            dotContainer.widthAnchor.constraint(equalToConstant: 14),
            dotContainer.heightAnchor.constraint(equalToConstant: 14)
        ])

        dotHalo.wantsLayer = true
        dotHalo.layer?.cornerRadius = 7
        dotHalo.layer?.backgroundColor = NSColor.systemRed.withAlphaComponent(0.24).cgColor
        dotHalo.translatesAutoresizingMaskIntoConstraints = false
        dotContainer.addSubview(dotHalo)

        dotCore.wantsLayer = true
        dotCore.layer?.cornerRadius = 4
        dotCore.layer?.backgroundColor = NSColor.systemRed.cgColor
        dotCore.translatesAutoresizingMaskIntoConstraints = false
        dotContainer.addSubview(dotCore)

        NSLayoutConstraint.activate([
            dotHalo.centerXAnchor.constraint(equalTo: dotContainer.centerXAnchor),
            dotHalo.centerYAnchor.constraint(equalTo: dotContainer.centerYAnchor),
            dotHalo.widthAnchor.constraint(equalToConstant: 14),
            dotHalo.heightAnchor.constraint(equalToConstant: 14),
            dotCore.centerXAnchor.constraint(equalTo: dotContainer.centerXAnchor),
            dotCore.centerYAnchor.constraint(equalTo: dotContainer.centerYAnchor),
            dotCore.widthAnchor.constraint(equalToConstant: 8),
            dotCore.heightAnchor.constraint(equalToConstant: 8)
        ])

        waveform.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            waveform.widthAnchor.constraint(equalToConstant: 44),
            waveform.heightAnchor.constraint(equalToConstant: 18)
        ])

        statusLabel.font = NSFont.systemFont(ofSize: 12, weight: .semibold)
        statusLabel.textColor = .labelColor
        statusLabel.lineBreakMode = .byTruncatingTail

        timerLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .medium)
        timerLabel.textColor = .secondaryLabelColor

        charCountLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        charCountLabel.textColor = .tertiaryLabelColor
        charCountLabel.isHidden = true

        escPill.text = "Esc"

        let leftGroup = NSStackView(views: [dotContainer, waveform, statusLabel, timerLabel, charCountLabel])
        leftGroup.orientation = .horizontal
        leftGroup.alignment = .centerY
        leftGroup.spacing = 6

        let rightGroup = NSStackView(views: [hotkeyPill, escPill])
        rightGroup.orientation = .horizontal
        rightGroup.alignment = .centerY
        rightGroup.spacing = 5

        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        spacer.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let headerRow = NSStackView(views: [leftGroup, spacer, rightGroup])
        headerRow.orientation = .horizontal
        headerRow.alignment = .centerY
        headerRow.spacing = 8
        headerRow.translatesAutoresizingMaskIntoConstraints = false

        // Subtle hairline divider between header and transcript.
        divider.wantsLayer = true
        divider.layer?.backgroundColor = NSColor.separatorColor.withAlphaComponent(0.45).cgColor
        divider.translatesAutoresizingMaskIntoConstraints = false
        divider.heightAnchor.constraint(equalToConstant: 0.5).isActive = true
        divider.isHidden = true

        // Auto-scrolling transcript viewport.
        textView.isEditable = false
        textView.isSelectable = false
        textView.drawsBackground = false
        textView.textContainerInset = NSSize(width: 0, height: 2)
        textView.textContainer?.lineFragmentPadding = 0
        textView.textContainer?.widthTracksTextView = true
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]

        scrollView.documentView = textView
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder
        scrollView.hasVerticalScroller = false
        scrollView.hasHorizontalScroller = false
        scrollView.autohidesScrollers = true
        scrollView.translatesAutoresizingMaskIntoConstraints = false

        transcriptMaskHost.wantsLayer = true
        transcriptMaskHost.translatesAutoresizingMaskIntoConstraints = false
        transcriptMaskHost.addSubview(scrollView)
        transcriptMaskHost.isHidden = true

        NSLayoutConstraint.activate([
            scrollView.leadingAnchor.constraint(equalTo: transcriptMaskHost.leadingAnchor),
            scrollView.trailingAnchor.constraint(equalTo: transcriptMaskHost.trailingAnchor),
            scrollView.topAnchor.constraint(equalTo: transcriptMaskHost.topAnchor),
            scrollView.bottomAnchor.constraint(equalTo: transcriptMaskHost.bottomAnchor)
        ])

        let heightConstraint = transcriptMaskHost.heightAnchor.constraint(equalToConstant: 24)
        heightConstraint.isActive = true
        transcriptHeightConstraint = heightConstraint

        // Top fade gradient (only attached when transcript overflows max height).
        fadeMaskLayer.colors = [
            NSColor.clear.cgColor,
            NSColor.black.cgColor,
            NSColor.black.cgColor
        ]
        fadeMaskLayer.locations = [0.0, 0.16, 1.0]
        // Non-flipped CALayer coordinates: y=1 is top, y=0 is bottom.
        fadeMaskLayer.startPoint = CGPoint(x: 0.5, y: 1.0)
        fadeMaskLayer.endPoint = CGPoint(x: 0.5, y: 0.0)

        let rootStack = NSStackView(views: [headerRow, divider, transcriptMaskHost])
        rootStack.orientation = .vertical
        rootStack.alignment = .leading
        rootStack.spacing = 8
        rootStack.edgeInsets = NSEdgeInsets(
            top: Self.verticalInset,
            left: Self.horizontalInset,
            bottom: Self.verticalInset,
            right: Self.horizontalInset
        )
        rootStack.translatesAutoresizingMaskIntoConstraints = false

        vibrancy.addSubview(rootStack)
        NSLayoutConstraint.activate([
            rootStack.leadingAnchor.constraint(equalTo: vibrancy.leadingAnchor),
            rootStack.trailingAnchor.constraint(equalTo: vibrancy.trailingAnchor),
            rootStack.topAnchor.constraint(equalTo: vibrancy.topAnchor),
            rootStack.bottomAnchor.constraint(equalTo: vibrancy.bottomAnchor),
            headerRow.widthAnchor.constraint(equalTo: rootStack.widthAnchor, constant: -Self.horizontalInset * 2),
            divider.widthAnchor.constraint(equalTo: rootStack.widthAnchor, constant: -Self.horizontalInset * 2),
            transcriptMaskHost.widthAnchor.constraint(equalTo: rootStack.widthAnchor, constant: -Self.horizontalInset * 2)
        ])

        contentView = vibrancy
    }

    public func present(anchor: NSRect, hotkeyLabel: String, loadingModel: Bool = false) {
        flashDismissTask?.cancel()
        flashDismissTask = nil
        anchorCaret = anchor
        lastRenderedText = ""
        isOverflowing = false

        let screen = NSScreen.screens.first(where: { $0.frame.contains(anchor.origin) }) ?? NSScreen.main
        let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        preferBelowCaret = (anchor.minY - 250) >= visible.minY

        startPulseAnimation()
        update(
            text: "",
            level: 0,
            elapsedMs: 0,
            hotkeyLabel: hotkeyLabel,
            errorMessage: nil,
            listening: true,
            loadingModel: loadingModel
        )
    }

    public func update(
        text: String,
        level: Float,
        elapsedMs: UInt64,
        hotkeyLabel: String,
        errorMessage: String?,
        listening: Bool,
        loadingModel: Bool = false
    ) {
        let isError = errorMessage != nil
        dotContainer.isHidden = isError
        waveform.isHidden = isError
        timerLabel.isHidden = isError
        hotkeyPill.isHidden = isError || !listening
        escPill.isHidden = isError

        if let errorMessage {
            statusLabel.stringValue = errorMessage
            statusLabel.textColor = .systemRed
            charCountLabel.isHidden = true
            stopPulseAnimation()
        } else {
            let dotColor: NSColor = if loadingModel {
                .systemBlue
            } else if listening {
                .systemRed
            } else {
                .systemOrange
            }
            dotCore.layer?.backgroundColor = dotColor.cgColor
            dotHalo.layer?.backgroundColor = dotColor.withAlphaComponent(0.24).cgColor
            waveform.update(level: level, listening: listening)

            if loadingModel {
                statusLabel.stringValue = listening
                    ? "正在加载语音模型…（可直接说话）"
                    : "正在加载语音模型并出字…"
            } else {
                statusLabel.stringValue = listening ? "聆听中" : "生成最终稿…"
            }
            statusLabel.textColor = .labelColor

            let secs = Int(elapsedMs / 1000)
            timerLabel.stringValue = String(format: "%d:%02d", secs / 60, secs % 60)
            hotkeyPill.text = "松开 \(hotkeyLabel)"

            if !listening && !loadingModel {
                stopPulseAnimation()
            } else {
                startPulseAnimation()
            }
        }

        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasText = !trimmed.isEmpty
        divider.isHidden = !hasText
        transcriptMaskHost.isHidden = !hasText

        if hasText {
            let count = trimmed.count
            charCountLabel.isHidden = count < 20
            charCountLabel.stringValue = "· \(count) 字"
        } else {
            charCountLabel.isHidden = true
        }

        let targetWidth = computePanelWidth(for: trimmed, isError: isError, loadingModel: loadingModel)
        let contentWidth = targetWidth - Self.horizontalInset * 2

        if hasText {
            if trimmed != lastRenderedText {
                lastRenderedText = trimmed
                applyStyledTranscript(trimmed)
            }
            let measuredHeight = measureTranscriptHeight(width: contentWidth)
            let clampedHeight = max(24, min(Self.maxTranscriptHeight, measuredHeight))
            transcriptHeightConstraint?.constant = clampedHeight
            isOverflowing = measuredHeight > Self.maxTranscriptHeight + 2
        } else {
            lastRenderedText = ""
            isOverflowing = false
        }

        relayoutAndOrderFront(width: targetWidth, hasText: hasText)
    }

    public func flash(message: String, anchor: NSRect?, isError: Bool) {
        if let anchor {
            anchorCaret = anchor
            let screen = NSScreen.screens.first(where: { $0.frame.contains(anchor.origin) }) ?? NSScreen.main
            let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
            preferBelowCaret = (anchor.minY - 80) >= visible.minY
        }
        flashDismissTask?.cancel()
        stopPulseAnimation()

        dotContainer.isHidden = true
        waveform.isHidden = true
        timerLabel.isHidden = true
        charCountLabel.isHidden = true
        hotkeyPill.isHidden = true
        escPill.isHidden = true
        divider.isHidden = true
        transcriptMaskHost.isHidden = true
        lastRenderedText = ""
        isOverflowing = false

        statusLabel.stringValue = message
        statusLabel.textColor = isError ? .systemRed : .labelColor

        let msgWidth = ceil((message as NSString).size(withAttributes: [
            .font: NSFont.systemFont(ofSize: 12, weight: .semibold)
        ]).width)
        let width = max(220, min(Self.expandedWidth, msgWidth + Self.horizontalInset * 2 + 12))
        relayoutAndOrderFront(width: width, hasText: false)

        flashDismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(2.6))
            guard !Task.isCancelled else { return }
            self?.dismiss()
        }
    }

    public func dismiss() {
        flashDismissTask?.cancel()
        flashDismissTask = nil
        stopPulseAnimation()
        anchorCaret = nil
        lastRenderedText = ""
        isOverflowing = false
        orderOut(nil)
    }

    // MARK: - Typography & Layout Helpers

    private func transcriptAttributes() -> [NSAttributedString.Key: Any] {
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 4.5
        style.lineBreakMode = .byWordWrapping
        return [
            .font: NSFont.systemFont(ofSize: 14.5, weight: .regular),
            .foregroundColor: NSColor.labelColor,
            .paragraphStyle: style
        ]
    }

    private func applyStyledTranscript(_ text: String) {
        let attributed = NSAttributedString(string: text, attributes: transcriptAttributes())
        textView.textStorage?.setAttributedString(attributed)
    }

    private func computePanelWidth(for text: String, isError: Bool, loadingModel: Bool = false) -> CGFloat {
        let minWidth: CGFloat = loadingModel ? 428 : Self.compactWidth
        if isError {
            return max(minWidth, 360)
        }
        if text.isEmpty {
            return minWidth
        }
        let oneLineWidth = ceil((text as NSString).size(withAttributes: [
            .font: NSFont.systemFont(ofSize: 14.5, weight: .regular)
        ]).width) + Self.horizontalInset * 2 + 8
        let screenMax = (NSScreen.main?.visibleFrame.width ?? 1440) * 0.44
        let cap = min(Self.expandedWidth, max(minWidth, screenMax))
        return max(minWidth, min(cap, oneLineWidth))
    }

    private func measureTranscriptHeight(width: CGFloat) -> CGFloat {
        guard let storage = textView.textStorage, storage.length > 0 else { return 24 }
        textView.setFrameSize(NSSize(width: width, height: 10_000))
        textView.textContainer?.containerSize = NSSize(width: width, height: CGFloat.greatestFiniteMagnitude)
        if let lm = textView.layoutManager, let tc = textView.textContainer {
            lm.ensureLayout(for: tc)
            let used = lm.usedRect(for: tc)
            return ceil(used.height) + 6
        }
        return 24
    }

    private func relayoutAndOrderFront(width: CGFloat, hasText: Bool) {
        let headerHeight: CGFloat = 22
        let transcriptH = hasText ? (transcriptHeightConstraint?.constant ?? 24) : 0
        let totalHeight: CGFloat = if hasText {
            Self.verticalInset * 2 + headerHeight + 8 + 0.5 + 8 + transcriptH
        } else {
            Self.verticalInset * 2 + headerHeight
        }

        let size = NSSize(width: ceil(width), height: ceil(totalHeight))
        let caret = anchorCaret ?? {
            let mouse = NSEvent.mouseLocation
            return NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
        }()
        let origin = stableOrigin(size: size, caret: caret)
        setFrame(NSRect(origin: origin, size: size), display: true)

        if hasText {
            let contentWidth = size.width - Self.horizontalInset * 2
            let fullHeight = max(transcriptH, measureTranscriptHeight(width: contentWidth))
            textView.setFrameSize(NSSize(width: contentWidth, height: fullHeight))
            scrollView.layoutSubtreeIfNeeded()
            let maxY = max(0, fullHeight - scrollView.contentView.bounds.height)
            scrollView.contentView.scroll(to: NSPoint(x: 0, y: maxY))
            scrollView.reflectScrolledClipView(scrollView.contentView)
            updateOverflowMask(size: NSSize(width: contentWidth, height: transcriptH))
        } else {
            transcriptMaskHost.layer?.mask = nil
        }

        orderFrontRegardless()
    }

    private func updateOverflowMask(size: NSSize) {
        if isOverflowing {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            fadeMaskLayer.frame = CGRect(origin: .zero, size: size)
            transcriptMaskHost.layer?.mask = fadeMaskLayer
            CATransaction.commit()
        } else {
            transcriptMaskHost.layer?.mask = nil
        }
    }

    private func stableOrigin(size: NSSize, caret: NSRect) -> NSPoint {
        let safeCaret: NSRect
        if caret.origin.x.isFinite && caret.origin.y.isFinite
            && caret.size.width.isFinite && caret.size.height.isFinite
        {
            safeCaret = caret
        } else {
            let mouse = NSEvent.mouseLocation
            safeCaret = NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
        }
        let screen = NSScreen.screens.first(where: { $0.frame.contains(safeCaret.origin) }) ?? NSScreen.main
        let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let margin: CGFloat = 12

        var x = safeCaret.origin.x
        var y: CGFloat = if preferBelowCaret {
            safeCaret.minY - size.height - 8
        } else {
            safeCaret.maxY + 8
        }

        if y < visible.minY + margin {
            y = visible.minY + margin
        }
        if y + size.height > visible.maxY - margin {
            y = visible.maxY - size.height - margin
        }
        if x + size.width > visible.maxX - margin {
            x = visible.maxX - size.width - margin
        }
        if x < visible.minX + margin {
            x = visible.minX + margin
        }
        return NSPoint(x: round(x), y: round(y))
    }

    // MARK: - Pulse Animation

    private func startPulseAnimation() {
        guard dotHalo.layer?.animation(forKey: "chime.voice.pulse") == nil else { return }
        let pulse = CABasicAnimation(keyPath: "opacity")
        pulse.fromValue = 1.0
        pulse.toValue = 0.22
        pulse.duration = 0.85
        pulse.autoreverses = true
        pulse.repeatCount = .infinity
        pulse.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        dotHalo.layer?.add(pulse, forKey: "chime.voice.pulse")
    }

    private func stopPulseAnimation() {
        dotHalo.layer?.removeAnimation(forKey: "chime.voice.pulse")
    }
}
