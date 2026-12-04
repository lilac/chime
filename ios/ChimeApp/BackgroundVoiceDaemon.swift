@preconcurrency import AVFoundation
import Foundation
import Observation
import UIKit

/// Background audio keepalive & in-context streaming offline voice daemon for `Chime.app` (`v2`).
///
/// First-principles iOS design:
/// - **NEVER runs 600M-parameter LLM inference on throttled background CPU** (eliminates 18s timeouts
///   and background Jetsam kills!).
/// - Streams hardware microphone buffers directly into Apple's 100% on-device Neural Engine speech
///   daemon (`AppleOnDeviceSpeechEngine`, `requiresOnDeviceRecognition = true`, ~0 MB app RAM).
/// - Publishes live streaming `partialText` + audio levels into `InlineVoiceOverlayView` right inside
///   WeChat / Notes, then runs `VoiceTextPolisher` (~1 ms) and writes atomically to `VoiceHandoffStore`.
@MainActor
@Observable
final class BackgroundVoiceDaemon {
    static let shared = BackgroundVoiceDaemon()

    private(set) var isKeepaliveActive: Bool = false
    private(set) var phase: VoiceBackgroundState.Phase = .inactive
    private(set) var lastError: String?

    private let keepaliveEngine = AVAudioEngine()
    private let speechEngine = AppleOnDeviceSpeechEngine()
    private var silentSourceNode: AVAudioSourceNode?
    private var inputTapInstalled: Bool = false
    private let captureGate = CaptureGate()
    private var isCapturingSpeech: Bool = false
    private var captureStartDate: Date?
    private var lastActivityDate: Date = Date()
    private var lastLevelPushTime: TimeInterval = 0
    private var smoothedLevel: Float = 0
    private var livePartialText: String = ""

    private final class CaptureGate: @unchecked Sendable {
        private let lock = NSLock()
        private var capturing = false

        var isCapturing: Bool {
            lock.lock()
            defer { lock.unlock() }
            return capturing
        }

        func setCapturing(_ active: Bool) {
            lock.lock()
            capturing = active
            lock.unlock()
        }
    }

    private var heartbeatTimer: Timer?
    private var startObserver: ChimeDarwinNotifier?
    private var stopObserver: ChimeDarwinNotifier?
    private var cancelObserver: ChimeDarwinNotifier?

    /// Automatically tears down background audio after 10 minutes of inactivity to preserve battery.
    private let idleTimeoutSeconds: TimeInterval = 600

    private init() {
        installObservers()
    }

    private func installObservers() {
        startObserver = ChimeDarwinNotifier(name: ChimeAppGroup.voiceBgStartNotificationName) {
            Task { @MainActor in
                await BackgroundVoiceDaemon.shared.handleRemoteStart()
            }
        }
        stopObserver = ChimeDarwinNotifier(name: ChimeAppGroup.voiceBgStopNotificationName) {
            Task { @MainActor in
                await BackgroundVoiceDaemon.shared.handleRemoteStop()
            }
        }
        cancelObserver = ChimeDarwinNotifier(name: ChimeAppGroup.voiceBgCancelNotificationName) {
            Task { @MainActor in
                await BackgroundVoiceDaemon.shared.handleRemoteCancel()
            }
        }
    }

    /// Activates ultra-light background audio keepalive for zero-switch in-context streaming dictation.
    @discardableResult
    func activateKeepalive(modelStore: VoiceModelStore) async -> Bool {
        _ = modelStore
        lastError = nil
        lastActivityDate = Date()

        let micGranted = await AVAudioApplication.requestRecordPermission()
        guard micGranted else {
            lastError = "未获得麦克风权限，请在「设置 → Chime」开启麦克风。"
            publishState(phase: .error, errorMessage: lastError)
            return false
        }

        let speechGranted = await AppleOnDeviceSpeechEngine.requestAuthorization()
        guard speechGranted else {
            lastError = "未获得离线语音识别权限，请在「设置 → Chime → 语音识别」开启。"
            publishState(phase: .error, errorMessage: lastError)
            return false
        }

        do {
            try startSilentAudioSession()
            if VoiceHotwordsStore.load().isEmpty {
                let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.voice")
                bridge.refreshSharedVoiceHotwords()
            }
            isKeepaliveActive = true
            phase = .standby
            publishState(phase: .standby)
            startHeartbeatTimer()
            return true
        } catch {
            lastError = "启动原地语音就绪失败：\(error.localizedDescription)"
            publishState(phase: .error, errorMessage: lastError)
            return false
        }
    }

    /// Temporarily yields audio capture while the foreground `DictationSheetView` records directly.
    func suspendForForegroundRecorder() {
        stopSpeechTapOnly()
        speechEngine.cancel()
        if inputTapInstalled {
            keepaliveEngine.inputNode.removeTap(onBus: 0)
            inputTapInstalled = false
        }
        if keepaliveEngine.isRunning {
            keepaliveEngine.stop()
        }
    }

    /// Resumes background standby keepalive after foreground `DictationSheetView` closes.
    func resumeKeepaliveIfNeeded() {
        guard isKeepaliveActive else { return }
        lastActivityDate = Date()
        do {
            try startSilentAudioSession()
            phase = .standby
            publishState(phase: .standby)
        } catch {
            deactivateKeepalive()
        }
    }

    func deactivateKeepalive() {
        heartbeatTimer?.invalidate()
        heartbeatTimer = nil
        stopSpeechTapOnly()
        speechEngine.cancel()
        if inputTapInstalled {
            keepaliveEngine.inputNode.removeTap(onBus: 0)
            inputTapInstalled = false
        }
        if keepaliveEngine.isRunning {
            keepaliveEngine.stop()
        }
        if let node = silentSourceNode {
            keepaliveEngine.detach(node)
            silentSourceNode = nil
        }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        isKeepaliveActive = false
        phase = .inactive
        publishState(phase: .inactive)
    }

    // MARK: - Audio Engine Keepalive & Streaming Speech Tap

    private func startSilentAudioSession() throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(
            .playAndRecord,
            mode: .default,
            options: [.mixWithOthers, .defaultToSpeaker, .allowBluetoothHFP]
        )
        try session.setPreferredSampleRate(16_000)
        try session.setActive(true, options: .notifyOthersOnDeactivation)

        if silentSourceNode == nil {
            let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1)!
            let node = Self.makeNonisolatedSilentSource(format: format)
            keepaliveEngine.attach(node)
            keepaliveEngine.connect(node, to: keepaliveEngine.mainMixerNode, format: format)
            keepaliveEngine.mainMixerNode.outputVolume = 0.0
            silentSourceNode = node
        }

        // Pre-install the hardware microphone tap WHILE IN FOREGROUND so iOS initializes `inputNode`
        // before backgrounding. When idle (`!captureGate.isCapturing`), buffers are discarded in O(1).
        if !inputTapInstalled {
            let inputNode = keepaliveEngine.inputNode
            let hwFormat = inputNode.outputFormat(forBus: 0)
            if hwFormat.sampleRate > 0, hwFormat.channelCount > 0 {
                let engine = speechEngine
                let gate = captureGate
                inputNode.removeTap(onBus: 0)
                Self.installNonisolatedTap(
                    on: inputNode,
                    hwFormat: hwFormat,
                    gate: gate,
                    onRawBuffer: { buffer in
                        engine.appendAudioBuffer(buffer)
                    },
                    onLevel: { level in
                        Task { @MainActor in
                            BackgroundVoiceDaemon.shared.handleRemoteLevel(level)
                        }
                    }
                )
                inputTapInstalled = true
            }
        }

        if !keepaliveEngine.isRunning {
            keepaliveEngine.prepare()
            try keepaliveEngine.start()
        }
    }

    private nonisolated static func makeNonisolatedSilentSource(format: AVAudioFormat) -> AVAudioSourceNode {
        AVAudioSourceNode(format: format) { _, _, frameCount, audioBufferList -> OSStatus in
            let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
            for buf in abl {
                if let ptr = buf.mData {
                    memset(ptr, 0, Int(buf.mDataByteSize))
                }
            }
            _ = frameCount
            return noErr
        }
    }

    private func startHeartbeatTimer() {
        heartbeatTimer?.invalidate()
        heartbeatTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { _ in
            Task { @MainActor in
                BackgroundVoiceDaemon.shared.onHeartbeatTick()
            }
        }
    }

    private func onHeartbeatTick() {
        guard isKeepaliveActive else { return }
        if !isCapturingSpeech && phase == .standby,
           Date().timeIntervalSince(lastActivityDate) > idleTimeoutSeconds
        {
            deactivateKeepalive()
            return
        }
        let elapsed = isCapturingSpeech ? Date().timeIntervalSince(captureStartDate ?? Date()) : 0
        publishState(
            phase: phase,
            level: isCapturingSpeech ? smoothedLevel : 0,
            elapsedSeconds: elapsed,
            partialText: isCapturingSpeech && !livePartialText.isEmpty ? livePartialText : nil,
            notify: false
        )
    }

    private func handleRemoteStart() async {
        guard isKeepaliveActive, !isCapturingSpeech else { return }
        lastActivityDate = Date()
        livePartialText = ""

        do {
            if !keepaliveEngine.isRunning || !inputTapInstalled {
                try startSilentAudioSession()
            }
            guard inputTapInstalled else {
                publishState(phase: .error, errorMessage: "麦克风通道不可用，请切回 Chime 重新激活")
                return
            }
            try speechEngine.startSession(contextualStrings: VoiceHotwordsStore.load()) { partial in
                Task { @MainActor in
                    BackgroundVoiceDaemon.shared.handlePartialTranscript(partial)
                }
            }
            isCapturingSpeech = true
            captureStartDate = Date()
            smoothedLevel = 0
            captureGate.setCapturing(true)
            phase = .listening
            publishState(phase: .listening, level: 0.08, elapsedSeconds: 0, partialText: nil)
        } catch {
            publishState(phase: .error, errorMessage: error.localizedDescription)
        }
    }

    private func handlePartialTranscript(_ text: String) {
        guard isCapturingSpeech else { return }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != livePartialText else { return }
        livePartialText = trimmed
        let elapsed = Date().timeIntervalSince(captureStartDate ?? Date())
        publishState(
            phase: .listening,
            level: smoothedLevel,
            elapsedSeconds: elapsed,
            partialText: livePartialText
        )
    }

    private func handleRemoteLevel(_ rawLevel: Float) {
        guard isCapturingSpeech else { return }
        let alpha: Float = rawLevel > smoothedLevel ? 0.65 : 0.30
        smoothedLevel = smoothedLevel + alpha * (rawLevel - smoothedLevel)
        let now = Date().timeIntervalSinceReferenceDate
        guard now - lastLevelPushTime >= 0.09 else { return }
        lastLevelPushTime = now
        let elapsed = Date().timeIntervalSince(captureStartDate ?? Date())
        publishState(
            phase: .listening,
            level: smoothedLevel,
            elapsedSeconds: elapsed,
            partialText: livePartialText.isEmpty ? nil : livePartialText
        )
    }

    private func handleRemoteStop() async {
        guard isCapturingSpeech else { return }
        lastActivityDate = Date()
        stopSpeechTapOnly()

        phase = .decoding
        let elapsed = Date().timeIntervalSince(captureStartDate ?? Date())
        publishState(
            phase: .decoding,
            level: 0,
            elapsedSeconds: elapsed,
            partialText: livePartialText.isEmpty ? nil : livePartialText
        )

        let (rawText, err) = await speechEngine.finish(timeoutSeconds: 1.5)
        let settings = ChimeSharedSettings.load()
        let candidate = rawText.isEmpty ? livePartialText : rawText
        let polished = VoiceTextPolisher.polish(
            candidate,
            style: settings.voiceOutputStyle,
            panguSpacing: settings.panguSpacing
        )
        livePartialText = ""

        if !polished.isEmpty {
            _ = VoiceHandoffStore.write(finalText: polished)
            phase = .standby
            publishState(phase: .standby)
        } else if let err, !err.isEmpty {
            phase = .error
            publishState(phase: .error, errorMessage: err)
            scheduleRecoveryToStandby(delay: 2.0)
        } else {
            phase = .error
            publishState(phase: .error, errorMessage: "未检测到有效语音，请靠近麦克风重试")
            scheduleRecoveryToStandby(delay: 1.6)
        }
    }

    private func scheduleRecoveryToStandby(delay: Double) {
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(delay))
            if self.phase == .error && self.isKeepaliveActive {
                self.phase = .standby
                self.publishState(phase: .standby)
            }
        }
    }

    private func handleRemoteCancel() async {
        lastActivityDate = Date()
        stopSpeechTapOnly()
        livePartialText = ""
        speechEngine.cancel()
        if isKeepaliveActive {
            phase = .standby
            publishState(phase: .standby)
        }
    }

    private func stopSpeechTapOnly() {
        captureGate.setCapturing(false)
        if isCapturingSpeech {
            isCapturingSpeech = false
            smoothedLevel = 0
        }
    }

    private func publishState(
        phase: VoiceBackgroundState.Phase,
        level: Float = 0,
        elapsedSeconds: Double = 0,
        partialText: String? = nil,
        errorMessage: String? = nil,
        notify: Bool = true
    ) {
        VoiceBackgroundStateStore.write(
            VoiceBackgroundState(
                phase: phase,
                heartbeatTimestamp: Date().timeIntervalSince1970,
                level: level,
                elapsedSeconds: elapsedSeconds,
                partialText: partialText,
                errorMessage: errorMessage
            ),
            notify: notify
        )
    }

    private nonisolated static func installNonisolatedTap(
        on inputNode: AVAudioInputNode,
        hwFormat: AVAudioFormat,
        gate: CaptureGate,
        onRawBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        onLevel: @escaping @Sendable (Float) -> Void
    ) {
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { buffer, _ in
            guard gate.isCapturing else { return }
            onRawBuffer(buffer)
            if let ptr = buffer.floatChannelData?[0], buffer.frameLength > 0 {
                let level = Self.computePerceptualLevel(ptr: ptr, count: Int(buffer.frameLength))
                onLevel(level)
            }
        }
    }

    private nonisolated static func computePerceptualLevel(ptr: UnsafePointer<Float>, count: Int) -> Float {
        guard count > 0 else { return 0 }
        var sumSq: Float = 0
        var peak: Float = 0
        let strideStep = max(1, count / 256)
        var n = 0
        var i = 0
        while i < count {
            let a = abs(ptr[i])
            if a > peak { peak = a }
            sumSq += a * a
            n += 1
            i += strideStep
        }
        let rms = sqrt(sumSq / Float(max(1, n)))
        let blended = rms * 0.72 + peak * 0.28
        let db = 20.0 * log10f(max(blended, 1e-6))
        let normalized = max(0.0, min(1.0, (db + 56.0) / 46.0))
        return powf(normalized, 1.2)
    }
}
