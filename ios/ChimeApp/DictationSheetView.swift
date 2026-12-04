import SwiftUI
import UIKit

/// Foreground offline voice dictation sheet launched via `chime://dictate` (`DES-359 §5.1 Mode A`).
///
/// Captures 16 kHz mono PCM via `AVAudioEngine`, feeds the warm shared `ChimeVoiceBackend`,
/// visualizes live dB-scaled speech energy with an audio-reactive waveform & pulsing orb, and
/// atomically hands finalized text back to `ChimeKeyboard.appex` via App Group + Darwin Notification.
struct DictationSheetView: View {
    @Environment(\.dismiss) private var dismiss

    let modelStore: VoiceModelStore
    let settings: ChimeSharedSettings
    let autoStart: Bool
    var keepaliveHintVisible: Bool = false
    let onCommittedLocally: ((String) -> Void)?

    @State private var audioManager = AudioCaptureManager()
    @State private var backend: any ChimeVoiceBackend = ChimeVoiceBackendFactory.shared
    @State private var transcript: String = ""
    @State private var errorNotice: String?
    @State private var isLoadingModel: Bool = false
    @State private var isDecoding: Bool = false
    @State private var handoffSaved: Bool = false
    @State private var copiedFeedback: Bool = false
    @State private var metricsLabel: String = ""
    @State private var hasAutoStarted: Bool = false

    private var hasTranscript: Bool {
        !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        NavigationStack {
            ZStack {
                Color(.systemGroupedBackground)
                    .ignoresSafeArea()

                VStack(spacing: 20) {
                    statusPill
                        .padding(.top, 4)

                    if keepaliveHintVisible || BackgroundVoiceDaemon.shared.isKeepaliveActive {
                        HStack(spacing: 6) {
                            Image(systemName: "waveform.badge.checkmark")
                                .foregroundStyle(.green)
                            Text("后台原地语音已激活 · 切回原 App 后 10 分钟内可直接原地说话")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .background(Color.green.opacity(0.10), in: Capsule())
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
            .navigationTitle("离线听写")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("关闭") {
                        audioManager.stopRecording()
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
                audioManager.stopRecording()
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
            return modelStore.isModelReady ? .green : .secondary
        }()

        let labelText: String = {
            if let err = errorNotice { return err }
            if isLoadingModel { return "正在加载本机语音模型…" }
            if audioManager.isRecording { return "正在本地录音 · 音频绝不上传" }
            if isDecoding { return "正在设备端离线识别…" }
            if handoffSaved { return "已回填至键盘 · 切回原 App 自动上屏" }
            if !modelStore.isModelReady { return "尚未下载离线语音模型" }
            return "100% 本机离线就绪"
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

    // MARK: - Editorial Transcript Canvas

    private var transcriptCanvas: some View {
        ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .fill(Color(.secondarySystemGroupedBackground))
                .shadow(color: Color.black.opacity(0.04), radius: 10, x: 0, y: 4)

            VStack(alignment: .leading, spacing: 0) {
                ZStack(alignment: .topLeading) {
                    if transcript.isEmpty {
                        Text(audioManager.isRecording
                             ? "请直接开口说话，说完点击下方红色按钮结束…"
                             : "点击下方麦克风开始 100% 本机离线听写")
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

    // MARK: - Live Audio-Reactive Symmetric Waveform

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
                        // Gentle sinusoidal window tapers outer bars while keeping the center expressive.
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
            .frame(height: 64)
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

    // MARK: - Studio Bottom Control Dock

    private var studioControlDock: some View {
        HStack(spacing: 0) {
            // Left: Re-record / clear button
            Button {
                Task { await restartFreshRecording() }
            } label: {
                VStack(spacing: 5) {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.system(size: 18, weight: .semibold))
                        .frame(width: 50, height: 50)
                        .background(Color(.secondarySystemGroupedBackground), in: Circle())
                    Text("重录")
                        .font(.caption2.weight(.medium))
                }
                .foregroundStyle(hasTranscript && !audioManager.isRecording && !isDecoding ? .primary : .tertiary)
            }
            .disabled(!hasTranscript || audioManager.isRecording || isDecoding)
            .frame(width: 78)

            Spacer()

            // Center: Tactile audio-reactive hero mic / stop orb
            ZStack {
                if audioManager.isRecording {
                    let level = CGFloat(audioManager.currentLevel)
                    Circle()
                        .fill(Color.red.opacity(0.14))
                        .frame(width: 76, height: 76)
                        .scaleEffect(1.16 + level * 0.62)
                        .animation(.easeOut(duration: 0.12), value: audioManager.currentLevel)

                    Circle()
                        .fill(Color.red.opacity(0.22))
                        .frame(width: 76, height: 76)
                        .scaleEffect(1.06 + level * 0.34)
                        .animation(.easeOut(duration: 0.10), value: audioManager.currentLevel)
                }

                Button {
                    Task { await toggleRecording() }
                } label: {
                    ZStack {
                        Circle()
                            .fill(orbGradient)
                            .frame(width: 76, height: 76)
                            .shadow(
                                color: (audioManager.isRecording ? Color.red : Color.blue).opacity(0.32),
                                radius: 14,
                                x: 0,
                                y: 6
                            )

                        if isDecoding || isLoadingModel {
                            ProgressView()
                                .progressViewStyle(.circular)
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

            // Right: Commit & handoff back to keyboard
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
                    Text(handoffSaved ? "已就绪" : "回填")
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

    // MARK: - Actions & Audio Pipeline

    private func prepareAndAutoStartIfNeeded() async {
        guard !hasAutoStarted else { return }
        hasAutoStarted = true
        modelStore.refreshInstalledState()

        if backend.isNativeInferenceAvailable,
           let packDir = ChimeAppGroup.activeVoicePackDirectory(),
           modelStore.isModelReady
        {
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
        handoffSaved = false
        metricsLabel = ""
        errorNotice = nil
        await toggleRecording()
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
            handoffSaved = false
        }
        metricsLabel = ""
        modelStore.refreshInstalledState()

        if backend.isNativeInferenceAvailable {
            guard let packDir = ChimeAppGroup.activeVoicePackDirectory(), modelStore.isModelReady else {
                errorNotice = "请先在「离线语音」页面下载并校验语音模型"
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
        }

        await backend.resetAudio()
        await backend.setCPUMode(false)
        BackgroundVoiceDaemon.shared.suspendForForegroundRecorder()
        let activeBackend = backend
        let started = await audioManager.startRecording { chunk in
            // Strictly ordered synchronous O(1) push directly into Mutex-protected Rust PCM buffer
            // (eliminates unordered `Task {}` frames & tail truncation on Stop!).
            activeBackend.pushPCMSync(chunk)
        }
        if started {
            UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        } else if let err = audioManager.errorMessage {
            errorNotice = err
        }
    }

    private func finalizeTranscription() async {
        isDecoding = true
        await backend.setCPUMode(false)
        let res = await backend.flush(systemPrompt: "", outputStyle: settings.voiceOutputStyle)
        isDecoding = false
        if keepaliveHintVisible && !BackgroundVoiceDaemon.shared.isKeepaliveActive {
            _ = await BackgroundVoiceDaemon.shared.activateKeepalive(modelStore: modelStore)
        } else {
            BackgroundVoiceDaemon.shared.resumeKeepaliveIfNeeded()
        }

        if res.audioMs > 0 {
            let secs = Double(res.audioMs) / 1000.0
            metricsLabel = String(format: "%.1fs 语音 → %llu ms 离线识别", secs, res.elapsedMs)
        }
        if let err = res.error, !err.isEmpty {
            errorNotice = err
            UINotificationFeedbackGenerator().notificationOccurred(.error)
        } else if res.text.isEmpty {
            errorNotice = "未检测到有效语音，请靠近麦克风重试"
        } else {
            if transcript.isEmpty {
                transcript = res.text
            } else {
                transcript.append(res.text)
            }
            UINotificationFeedbackGenerator().notificationOccurred(.success)
            // Automatically stage handoff when opened from the keyboard so switching back inserts immediately!
            if autoStart {
                _ = VoiceHandoffStore.write(finalText: transcript.trimmingCharacters(in: .whitespacesAndNewlines))
                handoffSaved = true
            }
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
            errorNotice = "未检测到 App Group 共享容器，文本已保留在应用内"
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
