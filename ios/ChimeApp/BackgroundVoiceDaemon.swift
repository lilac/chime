@preconcurrency import AVFoundation
import Foundation
import Observation
import UIKit

/// Background audio keepalive & in-context offline voice daemon for `Chime.app` (`Mode B`).
///
/// Once activated by a one-time foreground visit (`chime://dictate?mode=keepalive`), this daemon:
/// 1. Keeps an iOS-sanctioned `UIBackgroundModes = audio` session alive (silent 0.0f mixer output)
///    for up to 10 minutes of idle time so `ChimeKeyboard.appex` can trigger in-context voice
///    dictation right inside WeChat / Notes without switching apps again.
/// 2. Listens to App Group Darwin notifications (`voiceBgStart` / `voiceBgStop` / `voiceBgCancel`).
/// 3. Streams 16 kHz mono PCM into `ChimeVoiceBackendFactory.shared`, switches MLX to
///    `Device::cpu()` (Apple Accelerate) whenever running in background so iOS never rejects
///    background Metal GPU submissions, and writes finalized text atomically to `VoiceHandoffStore`.
@MainActor
@Observable
final class BackgroundVoiceDaemon {
    static let shared = BackgroundVoiceDaemon()

    private(set) var isKeepaliveActive: Bool = false
    private(set) var phase: VoiceBackgroundState.Phase = .inactive
    private(set) var lastError: String?

    private let keepaliveEngine = AVAudioEngine()
    private var silentSourceNode: AVAudioSourceNode?
    private var inputTapInstalled: Bool = false
    private let captureGate = CaptureGate()
    private var isCapturingSpeech: Bool = false
    private var captureStartDate: Date?
    private var lastActivityDate: Date = Date()
    private var lastLevelPushTime: TimeInterval = 0
    private var smoothedLevel: Float = 0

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

    /// Activates background audio keepalive and pre-warms the resident offline ASR weights.
    @discardableResult
    func activateKeepalive(modelStore: VoiceModelStore) async -> Bool {
        lastError = nil
        lastActivityDate = Date()

        let granted = await AVAudioApplication.requestRecordPermission()
        guard granted else {
            lastError = "未获得麦克风权限，请在「设置 → Chime」开启麦克风。"
            publishState(phase: .error, errorMessage: lastError)
            return false
        }

        let backend = ChimeVoiceBackendFactory.shared
        if backend.isNativeInferenceAvailable,
           let packDir = ChimeAppGroup.activeVoicePackDirectory(),
           modelStore.isModelReady
        {
            do {
                try await backend.loadModel(at: packDir)
            } catch {
                lastError = error.localizedDescription
                publishState(phase: .error, errorMessage: lastError)
                return false
            }
        }

        do {
            try startSilentAudioSession()
            isKeepaliveActive = true
            phase = .standby
            publishState(phase: .standby)
            startHeartbeatTimer()
            return true
        } catch {
            lastError = "启动后台语音保活失败：\(error.localizedDescription)"
            publishState(phase: .error, errorMessage: lastError)
            return false
        }
    }

    /// Temporarily yields audio capture while the foreground `DictationSheetView` records directly.
    func suspendForForegroundRecorder() {
        stopSpeechTapOnly()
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

    // MARK: - Audio Engine Keepalive & Remote Capture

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

        // Pre-install the hardware microphone input tap WHILE IN FOREGROUND so iOS initializes
        // `inputNode` before backgrounding. When idle (`!captureGate.isCapturing`), buffers are
        // discarded in O(1); when `voiceBgStart` fires from WeChat/Notes, PCM flows immediately!
        if !inputTapInstalled {
            let inputNode = keepaliveEngine.inputNode
            let hwFormat = inputNode.outputFormat(forBus: 0)
            if hwFormat.sampleRate > 0, hwFormat.channelCount > 0,
               let targetFormat = AVAudioFormat(
                   commonFormat: .pcmFormatFloat32,
                   sampleRate: 16_000,
                   channels: 1,
                   interleaved: false
               )
            {
                let converter = AVAudioConverter(from: hwFormat, to: targetFormat)
                let backend = ChimeVoiceBackendFactory.shared
                let gate = captureGate
                inputNode.removeTap(onBus: 0)
                Self.installNonisolatedTap(
                    on: inputNode,
                    hwFormat: hwFormat,
                    converter: converter,
                    targetFormat: targetFormat,
                    gate: gate,
                    onPCM: { chunk in
                        backend.pushPCMSync(chunk)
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
        publishState(phase: phase, level: isCapturingSpeech ? smoothedLevel : 0, elapsedSeconds: elapsed, notify: false)
    }

    private func handleRemoteStart() async {
        guard isKeepaliveActive, !isCapturingSpeech else { return }
        lastActivityDate = Date()

        let backend = ChimeVoiceBackendFactory.shared
        // Never cold-load MLX Metal weights while backgrounded (iOS terminates background Metal GPU
        // submissions); only load if we happen to be in foreground.
        if UIApplication.shared.applicationState != .background,
           backend.isNativeInferenceAvailable,
           let packDir = ChimeAppGroup.activeVoicePackDirectory()
        {
            try? await backend.loadModel(at: packDir)
        }
        await backend.resetAudio()

        do {
            if !keepaliveEngine.isRunning || !inputTapInstalled {
                try startSilentAudioSession()
            }
            guard inputTapInstalled else {
                publishState(phase: .error, errorMessage: "麦克风通道不可用，请切回 Chime 重新激活")
                return
            }
            isCapturingSpeech = true
            captureStartDate = Date()
            smoothedLevel = 0
            captureGate.setCapturing(true)
            phase = .listening
            publishState(phase: .listening, level: 0.08, elapsedSeconds: 0)
        } catch {
            publishState(phase: .error, errorMessage: error.localizedDescription)
        }
    }

    private func handleRemoteLevel(_ rawLevel: Float) {
        guard isCapturingSpeech else { return }
        let alpha: Float = rawLevel > smoothedLevel ? 0.65 : 0.30
        smoothedLevel = smoothedLevel + alpha * (rawLevel - smoothedLevel)
        let now = Date().timeIntervalSinceReferenceDate
        guard now - lastLevelPushTime >= 0.08 else { return }
        lastLevelPushTime = now
        let elapsed = Date().timeIntervalSince(captureStartDate ?? Date())
        publishState(phase: .listening, level: smoothedLevel, elapsedSeconds: elapsed)
    }

    private func handleRemoteStop() async {
        guard isCapturingSpeech else { return }
        lastActivityDate = Date()
        stopSpeechTapOnly()

        phase = .decoding
        let elapsed = Date().timeIntervalSince(captureStartDate ?? Date())
        publishState(phase: .decoding, level: 0, elapsedSeconds: elapsed)

        let backend = ChimeVoiceBackendFactory.shared
        let isBackground = UIApplication.shared.applicationState == .background
        // iOS forbids Metal GPU command buffers from backgrounded apps; transparently switch MLX
        // to Apple Accelerate CPU when backgrounded and Metal GPU when foregrounded.
        await backend.setCPUMode(isBackground)

        let settings = ChimeSharedSettings.load()
        let result = await backend.flush(systemPrompt: "", outputStyle: settings.voiceOutputStyle)
        await backend.setCPUMode(false)

        let trimmed = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            _ = VoiceHandoffStore.write(finalText: trimmed)
            phase = .standby
            publishState(phase: .standby)
        } else if let err = result.error, !err.isEmpty {
            phase = .error
            publishState(phase: .error, errorMessage: err)
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(2.0))
                if self.phase == .error && self.isKeepaliveActive {
                    self.phase = .standby
                    self.publishState(phase: .standby)
                }
            }
        } else {
            phase = .error
            publishState(phase: .error, errorMessage: "未检测到有效语音，请重试")
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(1.8))
                if self.phase == .error && self.isKeepaliveActive {
                    self.phase = .standby
                    self.publishState(phase: .standby)
                }
            }
        }
    }

    private func handleRemoteCancel() async {
        lastActivityDate = Date()
        stopSpeechTapOnly()
        // Immediately restore `.standby` BEFORE awaiting actor-isolated `resetAudio()` so cancel
        // never deadlocks behind an in-flight background CPU `flush()`.
        if isKeepaliveActive {
            phase = .standby
            publishState(phase: .standby)
        }
        await ChimeVoiceBackendFactory.shared.resetAudio()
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
        errorMessage: String? = nil,
        notify: Bool = true
    ) {
        VoiceBackgroundStateStore.write(
            VoiceBackgroundState(
                phase: phase,
                heartbeatTimestamp: Date().timeIntervalSince1970,
                level: level,
                elapsedSeconds: elapsedSeconds,
                errorMessage: errorMessage
            ),
            notify: notify
        )
    }

    private nonisolated static func installNonisolatedTap(
        on inputNode: AVAudioInputNode,
        hwFormat: AVAudioFormat,
        converter: AVAudioConverter?,
        targetFormat: AVAudioFormat,
        gate: CaptureGate,
        onPCM: @escaping @Sendable ([Float]) -> Void,
        onLevel: @escaping @Sendable (Float) -> Void
    ) {
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { buffer, _ in
            guard gate.isCapturing else { return }
            let samples = Self.convertTo16kMono(buffer: buffer, converter: converter, targetFormat: targetFormat)
            guard !samples.isEmpty else { return }
            let level = Self.computePerceptualLevel(samples)
            onPCM(samples)
            onLevel(level)
        }
    }

    private nonisolated static func convertTo16kMono(
        buffer: AVAudioPCMBuffer,
        converter: AVAudioConverter?,
        targetFormat: AVAudioFormat
    ) -> [Float] {
        if buffer.format.sampleRate == 16_000,
           buffer.format.channelCount == 1,
           let ptr = buffer.floatChannelData?[0]
        {
            return Array(UnsafeBufferPointer(start: ptr, count: Int(buffer.frameLength)))
        }
        guard let converter else { return [] }
        let ratio = targetFormat.sampleRate / buffer.format.sampleRate
        let outFrames = AVAudioFrameCount(max(1, Int(Double(buffer.frameLength) * ratio) + 16))
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outFrames) else {
            return []
        }
        final class InputFlag: @unchecked Sendable { var consumed = false }
        let flag = InputFlag()
        var convError: NSError?
        converter.convert(to: outBuffer, error: &convError) { _, outStatus in
            if flag.consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            flag.consumed = true
            outStatus.pointee = .haveData
            return buffer
        }
        guard convError == nil,
              outBuffer.frameLength > 0,
              let ptr = outBuffer.floatChannelData?[0]
        else {
            return []
        }
        return Array(UnsafeBufferPointer(start: ptr, count: Int(outBuffer.frameLength)))
    }

    private nonisolated static func computePerceptualLevel(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sumSq: Float = 0
        var peak: Float = 0
        for s in samples {
            let a = abs(s)
            if a > peak { peak = a }
            sumSq += s * s
        }
        let rms = sqrt(sumSq / Float(samples.count))
        let blended = rms * 0.72 + peak * 0.28
        let db = 20.0 * log10f(max(blended, 1e-6))
        let normalized = max(0.0, min(1.0, (db + 56.0) / 46.0))
        return powf(normalized, 1.2)
    }
}
