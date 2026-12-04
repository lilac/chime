@preconcurrency import AVFoundation
import SwiftUI
import UIKit

/// Foreground offline voice dictation studio launched from Home or via `chime://dictate`.
///
/// Dual-tier first-principles architecture:
/// - **Default (`appleOnDevice`, 0 MB download)**: streams real-time words as you speak via Apple's
///   100% on-device Neural Engine speech recognizer + `VoiceTextPolisher` filler/punctuation cleanup.
/// - **Optional Pro (`qwen3Pro`)**: runs Chime's `Qwen3-ASR-0.6B` strictly on foreground Metal GPU
///   (~0.5s bilingual accuracy) when the user explicitly opts in and downloads the pack.
struct DictationSheetView: View {
    @Environment(\.dismiss) private var dismiss

    let modelStore: VoiceModelStore
    let settings: ChimeSharedSettings
    let autoStart: Bool
    var keepaliveHintVisible: Bool = false
    let onCommittedLocally: ((String) -> Void)?

    @State private var audioManager = AudioCaptureManager()
    @State private var backend: any ChimeVoiceBackend = ChimeVoiceBackendFactory.shared
    @State private var appleSpeech = AppleOnDeviceSpeechEngine()
    @State private var transcript: String = ""
    @State private var committedPrefix: String = ""
    @State private var errorNotice: String?
    @State private var isLoadingModel: Bool = false
    @State private var isDecoding: Bool = false
    @State private var handoffSaved: Bool = false
    @State private var copiedFeedback: Bool = false
    @State private var metricsLabel: String = ""
    @State private var hasAutoStarted: Bool = false
    @State private var activeSessionUsesQwen3: Bool = false

    private var shouldUseQwen3Foreground: Bool {
        settings.voiceEngineMode == .qwen3Pro
            && backend.isNativeInferenceAvailable
            && modelStore.isModelReady
    }

    private var hasTranscript: Bool {
        !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        NavigationStack {
            ZStack {
                Color(.systemGroupedBackground)
                    .ignoresSafeArea()

                VStack(spacing: 18) {
                    statusPill
                        .padding(.top, 4)

                    if handoffSaved && autoStart {
                        HStack(spacing: 6) {
                            Image(systemName: "arrow.uturn.backward.circle.fill")
                                .foregroundStyle(.green)
                            Text("已准备就绪 · 点屏幕左上角返回原 App 自动上屏")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.green)
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .background(Color.green.opacity(0.12), in: Capsule())
                        .padding(.horizontal, 18)
                    } else if keepaliveHintVisible || BackgroundVoiceDaemon.shared.isKeepaliveActive {
                        HStack(spacing: 6) {
                            Image(systemName: "waveform.badge.checkmark")
                                .foregroundStyle(.blue)
                            Text("原地实时语音已就绪 · 切回微信可直接原地说话")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .background(Color.blue.opacity(0.08), in: Capsule())
                        .padding(.horizontal, 18)
                    }

                    transcriptCanvas
                        .padding(.horizontal, 18)

                    waveformStage
                        .padding(.horizontal, 18)

                    studioControlDock
                        .padding(.horizontal, 24)
                        .padding(.bottom, 16)
                }
            }
            .navigationTitle("离线语音")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("关闭") {
                        stopActiveRecording(keepSessionWarm: BackgroundVoiceDaemon.shared.isKeepaliveActive)
                        dismiss()
                    }
                }
                if hasTranscript {
                    ToolbarItem(placement: .topBarTrailing) {
                        Button {
                            UIPasteboard.general.string = transcript
                            copiedFeedback = true
                            UINotificationFeedbackGenerator().notificationOccurred(.success)
                            Task {
                                try? await Task.sleep(for: .seconds(1.5))
                                copiedFeedback = false
                            }
                        } label: {
                            Label(copiedFeedback ? "已复制" : "复制", systemImage: copiedFeedback ? "checkmark" : "doc.on.doc")
                                .font(.subheadline.weight(.medium))
                        }
                    }
                }
            }
            .task {
                await prepareAndAutoStartIfNeeded()
            }
            .onDisappear {
                stopActiveRecording(keepSessionWarm: BackgroundVoiceDaemon.shared.isKeepaliveActive)
                BackgroundVoiceDaemon.shared.resumeKeepaliveIfNeeded()
            }
        }
    }

    // MARK: - Status Capsule

    private var statusPill: some View {
        let dotColor: Color = {
            if errorNotice != nil { return .orange }
            if audioManager.isRecording { return .red }
            if isDecoding || isLoadingModel { return .indigo }
            if handoffSaved { return .green }
            return .green
        }()

        let labelText: String = {
            if let err = errorNotice { return err }
            if isLoadingModel { return "正在预热双语模型…" }
            if audioManager.isRecording {
                return activeSessionUsesQwen3
                    ? "正在录音 · 停止后由本机 GPU 双语精修"
                    : "正在端侧实时聆听 · 音频绝不上传"
            }
            if isDecoding { return "正在润色标点与口癖…" }
            if handoffSaved { return "已完成并写入键盘回填" }
            return shouldUseQwen3Foreground
                ? "Chime 双语增强已就绪 · 100% 离线"
                : "端侧实时流式已就绪 · 100% 离线"
        }()

        return HStack(spacing: 7) {
            Circle()
                .fill(dotColor)
                .frame(width: 8, height: 8)
                .scaleEffect(audioManager.isRecording ? (1.0 + CGFloat(audioManager.currentLevel) * 0.45) : 1.0)
                .animation(.easeOut(duration: 0.12), value: audioManager.currentLevel)
            Text(labelText)
                .font(.footnote.weight(.medium))
                .foregroundStyle(errorNotice != nil ? .orange : (handoffSaved ? .green : .secondary))
                .lineLimit(2)
                .multilineTextAlignment(.center)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(
            Capsule()
                .strokeBorder(Color.primary.opacity(0.06), lineWidth: 0.5)
        )
        .padding(.horizontal, 18)
    }

    // MARK: - Transcript Canvas

    private var transcriptCanvas: some View {
        ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .fill(Color(.secondarySystemGroupedBackground))
                .shadow(color: Color.black.opacity(0.04), radius: 10, x: 0, y: 4)

            VStack(alignment: .leading, spacing: 0) {
                ZStack(alignment: .topLeading) {
                    if transcript.isEmpty {
                        Text(audioManager.isRecording
                             ? "请直接开口说话，说完点下方红色按钮…"
                             : "点击下方麦克风开始 100% 离线听写")
                            .font(.system(size: 20, weight: .regular))
                            .foregroundStyle(.tertiary)
                            .padding(.horizontal, 20)
                            .padding(.top, 20)
                            .allowsHitTesting(false)
                    }

                    TextEditor(text: $transcript)
                        .font(.system(size: 21, weight: .regular))
                        .lineSpacing(6)
                        .scrollContentBackground(.hidden)
                        .padding(.horizontal, 15)
                        .padding(.top, 12)
                        .padding(.bottom, 8)
                }

                if !metricsLabel.isEmpty || hasTranscript {
                    HStack {
                        if !metricsLabel.isEmpty {
                            Text(metricsLabel)
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.tertiary)
                        }
                        Spacer()
                        if hasTranscript && !audioManager.isRecording && !isDecoding {
                            Button("清空") {
                                withAnimation(.easeOut(duration: 0.15)) {
                                    transcript = ""
                                    committedPrefix = ""
                                    handoffSaved = false
                                    metricsLabel = ""
                                }
                            }
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.horizontal, 18)
                    .padding(.bottom, 12)
                }
            }
        }
        .frame(maxHeight: .infinity)
        .frame(minHeight: 180)
    }

    // MARK: - Live Audio-Reactive Waveform

    private var waveformStage: some View {
        VStack(spacing: 10) {
            GeometryReader { geo in
                let bars = audioManager.waveformSamples
                let count = max(1, bars.count)
                let spacing: CGFloat = 3.5
                let barWidth = max(2.5, (geo.size.width - CGFloat(count - 1) * spacing) / CGFloat(count))
                let maxBarHeight = geo.size.height - 8

                HStack(alignment: .center, spacing: spacing) {
                    ForEach(Array(bars.enumerated()), id: \.offset) { idx, rawValue in
                        let t = Double(idx) / Double(max(1, count - 1))
                        let envelope = 0.38 + 0.62 * sin(Double.pi * t)
                        let activeLevel = audioManager.isRecording ? Double(rawValue) : 0.08
                        let barHeight = max(5, CGFloat(activeLevel * envelope) * maxBarHeight)

                        Capsule(style: .continuous)
                            .fill(barFillStyle)
                            .frame(width: barWidth, height: barHeight)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
                .animation(.interactiveSpring(response: 0.12, dampingFraction: 0.72), value: audioManager.waveformSamples)
            }
            .frame(height: 60)
            .padding(.horizontal, 14)
            .background(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(Color(.secondarySystemGroupedBackground))
            )

            Text(formattedDuration(audioManager.elapsedSeconds))
                .font(.system(size: 14, weight: .semibold, design: .monospaced))
                .foregroundStyle(audioManager.isRecording ? .primary : .tertiary)
                .contentTransition(.numericText())
        }
    }

    private var barFillStyle: AnyShapeStyle {
        if audioManager.isRecording {
            return AnyShapeStyle(
                LinearGradient(
                    colors: [Color.cyan, Color.blue, Color.indigo],
                    startPoint: .bottom,
                    endPoint: .top
                )
            )
        }
        if isDecoding {
            return AnyShapeStyle(Color.indigo.opacity(0.55))
        }
        return AnyShapeStyle(Color.secondary.opacity(0.28))
    }

    // MARK: - Control Dock

    private var studioControlDock: some View {
        HStack(alignment: .center) {
            Button {
                Task { await restartFreshRecording() }
            } label: {
                VStack(spacing: 5) {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(hasTranscript && !audioManager.isRecording ? .primary : .tertiary)
                        .frame(width: 50, height: 50)
                        .background(Color(.secondarySystemGroupedBackground), in: Circle())
                    Text("重录")
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(hasTranscript && !audioManager.isRecording ? .secondary : .tertiary)
                }
            }
            .disabled(!hasTranscript || audioManager.isRecording || isDecoding)
            .frame(width: 78)

            Spacer()

            ZStack {
                if audioManager.isRecording {
                    Circle()
                        .stroke(Color.red.opacity(0.25), lineWidth: 2)
                        .frame(width: 102, height: 102)
                        .scaleEffect(1.0 + CGFloat(audioManager.currentLevel) * 0.22)
                        .animation(.easeOut(duration: 0.14), value: audioManager.currentLevel)

                    Circle()
                        .fill(Color.red.opacity(0.12))
                        .frame(width: 92, height: 92)
                        .scaleEffect(1.0 + CGFloat(audioManager.currentLevel) * 0.16)
                        .animation(.easeOut(duration: 0.14), value: audioManager.currentLevel)
                }

                Button {
                    Task { await toggleRecording() }
                } label: {
                    ZStack {
                        Circle()
                            .fill(orbGradient)
                            .frame(width: 76, height: 76)
                            .shadow(
                                color: (audioManager.isRecording ? Color.red : Color.blue).opacity(0.35),
                                radius: 14,
                                x: 0,
                                y: 6
                            )

                        if isDecoding || isLoadingModel {
                            ProgressView()
                                .tint(.white)
                                .scaleEffect(1.15)
                        } else {
                            Image(systemName: audioManager.isRecording ? "stop.fill" : "mic.fill")
                                .font(.system(size: audioManager.isRecording ? 24 : 28, weight: .semibold))
                                .foregroundStyle(.white)
                                .contentTransition(.symbolEffect(.replace))
                        }
                    }
                }
                .disabled(isDecoding || isLoadingModel)
                .accessibilityLabel(audioManager.isRecording ? "停止录音" : "开始说话")
            }
            .frame(width: 112, height: 112)

            Spacer()

            Button {
                commitAndReturn()
            } label: {
                VStack(spacing: 5) {
                    Image(systemName: handoffSaved ? "checkmark" : "arrow.uturn.backward")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(canCommit ? .white : Color.secondary.opacity(0.5))
                        .frame(width: 50, height: 50)
                        .background(
                            canCommit
                                ? (handoffSaved ? Color.green : Color.blue)
                                : Color(.secondarySystemGroupedBackground),
                            in: Circle()
                        )
                    Text(handoffSaved ? "已回填" : "回填")
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(canCommit ? .primary : .tertiary)
                }
            }
            .disabled(!canCommit)
            .frame(width: 78)
        }
    }

    private var canCommit: Bool {
        hasTranscript && !audioManager.isRecording && !isDecoding
    }

    private var orbGradient: LinearGradient {
        if audioManager.isRecording {
            return LinearGradient(
                colors: [Color(red: 1.0, green: 0.32, blue: 0.30), Color(red: 0.88, green: 0.16, blue: 0.22)],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        }
        if isDecoding || isLoadingModel {
            return LinearGradient(
                colors: [Color.indigo, Color.blue],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        }
        return LinearGradient(
            colors: [Color.blue, Color.indigo],
            startPoint: .topLeading,
            endPoint: .bottomTrailing
        )
    }

    // MARK: - Actions & Dual-Tier Audio Pipeline

    private func prepareAndAutoStartIfNeeded() async {
        guard !hasAutoStarted else { return }
        hasAutoStarted = true
        modelStore.refreshInstalledState()

        if shouldUseQwen3Foreground, let packDir = ChimeAppGroup.activeVoicePackDirectory() {
            isLoadingModel = true
            do {
                try await backend.loadModel(at: packDir)
                errorNotice = nil
            } catch {
                errorNotice = error.localizedDescription
            }
            isLoadingModel = false
        }

        if autoStart && errorNotice == nil {
            await toggleRecording()
        } else if keepaliveHintVisible && errorNotice == nil {
            _ = await BackgroundVoiceDaemon.shared.activateKeepalive(modelStore: modelStore)
        }
    }

    private func restartFreshRecording() async {
        transcript = ""
        committedPrefix = ""
        handoffSaved = false
        metricsLabel = ""
        errorNotice = nil
        await toggleRecording()
    }

    private func stopActiveRecording(keepSessionWarm: Bool) {
        audioManager.stopRecording(deactivateSession: !keepSessionWarm)
        appleSpeech.cancel()
    }

    private func toggleRecording() async {
        if audioManager.isRecording {
            UIImpactFeedbackGenerator(style: .light).impactOccurred()
            let keepSessionWarm = keepaliveHintVisible || BackgroundVoiceDaemon.shared.isKeepaliveActive
            audioManager.stopRecording(deactivateSession: !keepSessionWarm)
            await finalizeTranscription()
            return
        }

        errorNotice = nil
        if handoffSaved {
            transcript = ""
            committedPrefix = ""
            handoffSaved = false
        } else {
            committedPrefix = transcript
        }
        metricsLabel = ""
        modelStore.refreshInstalledState()

        let useQwen3 = shouldUseQwen3Foreground
        activeSessionUsesQwen3 = useQwen3

        if useQwen3 {
            guard let packDir = ChimeAppGroup.activeVoicePackDirectory() else {
                errorNotice = "无法定位语音模型目录"
                return
            }
            do {
                isLoadingModel = true
                try await backend.loadModel(at: packDir)
                isLoadingModel = false
            } catch {
                isLoadingModel = false
                errorNotice = error.localizedDescription
                return
            }
            await backend.resetAudio()
            await backend.setCPUMode(false)
        } else {
            let speechGranted = await AppleOnDeviceSpeechEngine.requestAuthorization()
            guard speechGranted else {
                errorNotice = "请在 iOS「设置 → Chime → 语音识别」开启离线语音权限"
                return
            }
            let prefixSnapshot = committedPrefix
            do {
                try appleSpeech.startSession(contextualStrings: VoiceHotwordsStore.load()) { partial in
                    Task { @MainActor in
                        transcript = prefixSnapshot.isEmpty ? partial : (prefixSnapshot + partial)
                    }
                }
            } catch {
                errorNotice = error.localizedDescription
                return
            }
        }

        BackgroundVoiceDaemon.shared.suspendForForegroundRecorder()
        let activeBackend = backend
        let activeSpeech = appleSpeech
        let rawHandler: (@Sendable (AVAudioPCMBuffer) -> Void)?
        if useQwen3 {
            rawHandler = nil
        } else {
            rawHandler = { @Sendable buffer in
                activeSpeech.appendAudioBuffer(buffer)
            }
        }
        let started = await audioManager.startRecording(
            onRawBuffer: rawHandler,
            onPCM: { chunk in
                if useQwen3 {
                    activeBackend.pushPCMSync(chunk)
                }
            }
        )
        if started {
            UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        } else {
            appleSpeech.cancel()
            if let err = audioManager.errorMessage {
                errorNotice = err
            }
        }
    }

    private func finalizeTranscription() async {
        let startTime = Date()
        isDecoding = true
        let finalText: String
        let finalError: String?

        if activeSessionUsesQwen3 {
            await backend.setCPUMode(false)
            let biasPrompt = VoiceHotwordsStore.load().prefix(10).joined(separator: ", ")
            let res = await backend.flush(systemPrompt: biasPrompt, outputStyle: settings.voiceOutputStyle)
            let polished = VoiceTextPolisher.polish(
                res.text,
                style: settings.voiceOutputStyle,
                panguSpacing: settings.panguSpacing
            )
            finalText = polished
            finalError = res.error
            if res.audioMs > 0 {
                let secs = Double(res.audioMs) / 1000.0
                metricsLabel = String(format: "%.1fs 语音 · %llu ms 本机 GPU 识别", secs, res.elapsedMs)
            }
        } else {
            let (raw, err) = await appleSpeech.finish(timeoutSeconds: 1.5)
            let polished = VoiceTextPolisher.polish(
                raw,
                style: settings.voiceOutputStyle,
                panguSpacing: settings.panguSpacing
            )
            finalText = polished
            finalError = err
            let ms = Int(Date().timeIntervalSince(startTime) * 1000)
            if audioManager.elapsedSeconds > 0.1 {
                metricsLabel = String(format: "%.1fs 语音 · %d ms 端侧润色完成", audioManager.elapsedSeconds, ms)
            }
        }

        isDecoding = false

        if keepaliveHintVisible && !BackgroundVoiceDaemon.shared.isKeepaliveActive {
            _ = await BackgroundVoiceDaemon.shared.activateKeepalive(modelStore: modelStore)
        } else {
            BackgroundVoiceDaemon.shared.resumeKeepaliveIfNeeded()
        }

        if let err = finalError, !err.isEmpty, finalText.isEmpty {
            errorNotice = err
            UINotificationFeedbackGenerator().notificationOccurred(.error)
        } else if finalText.isEmpty {
            errorNotice = "未检测到有效语音，请靠近麦克风重试"
        } else {
            transcript = committedPrefix.isEmpty ? finalText : (committedPrefix + finalText)
            committedPrefix = transcript
            UINotificationFeedbackGenerator().notificationOccurred(.success)
            let trimmed = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
            if autoStart {
                _ = VoiceHandoffStore.write(finalText: trimmed)
                handoffSaved = true
            }
            onCommittedLocally?(trimmed)
        }
    }

    private func commitAndReturn() {
        let trimmed = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let wrote = VoiceHandoffStore.write(finalText: trimmed)
        onCommittedLocally?(trimmed)
        if wrote {
            handoffSaved = true
            errorNotice = nil
            UINotificationFeedbackGenerator().notificationOccurred(.success)
        } else {
            UIPasteboard.general.string = trimmed
            handoffSaved = true
            errorNotice = "已复制到剪贴板（开启「允许完全访问」可自动回填）"
        }
    }

    private func formattedDuration(_ seconds: TimeInterval) -> String {
        let clamped = max(0, seconds)
        let mins = Int(clamped) / 60
        let secs = Int(clamped) % 60
        let tenths = Int((clamped - floor(clamped)) * 10)
        return String(format: "%02d:%02d.%d", mins, secs, tenths)
    }
}
