import AppKit
import AVFoundation
import Carbon
import CChimeFFI
import Foundation
import InputMethodKit
import os

private let voiceLog = Logger(subsystem: "app.tyrchen.inputmethod.Chime", category: "voice")

/// Pure matcher for hold-to-talk modifier keys, handling stripped device bits from IMK IPC.
public struct VoiceHotkeySpec: Sendable, Equatable {
    public let keyCodes: [UInt16]
    public let flag: NSEvent.ModifierFlags
    public let deviceMask: UInt
    public let label: String

    public static let allDeviceMasks: UInt = 0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40 | 0x2000
    public static let chordModifiers: NSEvent.ModifierFlags = [.shift, .control, .option, .command, .function]

    public static func spec(for hotkey: String) -> VoiceHotkeySpec {
        switch hotkey {
        case "left_option":
            VoiceHotkeySpec(keyCodes: [0x3A], flag: .option, deviceMask: 0x20, label: "左 ⌥")
        case "any_option":
            VoiceHotkeySpec(keyCodes: [0x3A, 0x3D], flag: .option, deviceMask: 0x20 | 0x40, label: "⌥")
        case "right_command":
            VoiceHotkeySpec(keyCodes: [0x36], flag: .command, deviceMask: 0x10, label: "右 ⌘")
        case "right_control":
            VoiceHotkeySpec(keyCodes: [0x3E], flag: .control, deviceMask: 0x2000, label: "右 ⌃")
        case "fn":
            VoiceHotkeySpec(keyCodes: [0x3F], flag: .function, deviceMask: 0, label: "Fn")
        default:
            VoiceHotkeySpec(keyCodes: [0x3D], flag: .option, deviceMask: 0x40, label: "右 ⌥")
        }
    }

    /// Evaluates whether this hotkey is currently pressed using event flags, optional hardware
    /// fallback flags (when IMK strips low NX device bits), and the `keyCode`.
    public func isDown(
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags,
        hardwareRawFlags: UInt = 0,
        previousDown: Bool = false
    ) -> Bool {
        guard flags.contains(flag) else { return false }
        let raw = flags.rawValue
        let effectiveDeviceBits: UInt = if (raw & Self.allDeviceMasks) != 0 {
            raw & Self.allDeviceMasks
        } else {
            hardwareRawFlags & Self.allDeviceMasks
        }
        if deviceMask != 0 && effectiveDeviceBits != 0 {
            return (effectiveDeviceBits & deviceMask) != 0
        }
        if keyCodes.contains(keyCode) {
            return true
        }
        if deviceMask == (0x20 | 0x40) || deviceMask == 0 {
            return true
        }
        return previousDown
    }

    public func hasOtherChordModifiers(_ flags: NSEvent.ModifierFlags) -> Bool {
        !flags.intersection(Self.chordModifiers.subtracting(flag)).isEmpty
    }
}

/// Decoded flight-recorder telemetry from `chime_voice_snapshot`.
struct VoiceDebugTraceDTO: Decodable {
    let pass1_draft: String?
    let rag_terms: [String]?
    let pass2_raw: String?
    let noop_guarded: Bool?
    let pass1_ms: UInt64?
    let pass2_ms: UInt64?
    let audio_ms: UInt64?
    let wav_path: String?
    let model_version: String?
    let stage_trace: String?
}

/// Decoded JSON snapshot from `chime_voice_snapshot`.
struct VoiceSnapshotDTO: Decodable {
    let state: String
    let text: String
    let level: Float
    let elapsed_ms: UInt64
    let busy: Bool
    let loading_model: Bool?
    let error: String?
    let limit_reached: Bool
    let commit_chunks: [String]?
    let replace_prev: Bool?
    let noop: Bool?
    let native_written: Bool?
    let debug: VoiceDebugTraceDTO?
}

/// Extracts mono `f32` PCM from any hardware audio format (1..N channels, float32/int16/int32,
/// interleaved or planar) and resamples cleanly to `16 kHz` with boxcar anti-aliasing.
///
/// Avoids `AVAudioConverter` channel-layout pitfalls on multi-channel USB/Studio Display mics and
/// Bluetooth HFP sample-rate switches.
public enum VoiceAudioResampler {
    /// Downmixes and resamples `samples` (mono `f32` at `sourceRate`) to `targetRate`.
    public static func resampleMono(
        _ mono: [Float],
        sourceRate: Double,
        targetRate: Double = 16_000
    ) -> [Float] {
        guard !mono.isEmpty, sourceRate.isFinite, sourceRate > 0, targetRate.isFinite, targetRate > 0 else {
            return []
        }
        if abs(sourceRate - targetRate) < 1.0 {
            return mono
        }
        let ratio = sourceRate / targetRate
        let outCount = Int((Double(mono.count) / ratio).rounded(.down))
        guard outCount > 0 else { return [] }

        var out = [Float]()
        out.reserveCapacity(outCount)
        if ratio > 1.25 {
            // Boxcar anti-aliased decimation (e.g. 48 kHz -> 16 kHz averages 3 source samples).
            for i in 0..<outCount {
                let start = Int(floor(Double(i) * ratio))
                let end = min(mono.count, max(start + 1, Int(ceil(Double(i + 1) * ratio))))
                var sum: Float = 0
                for j in start..<end {
                    sum += mono[j]
                }
                out.append(sum / Float(end - start))
            }
        } else {
            let maxIdx = mono.count - 1
            for i in 0..<outCount {
                let pos = Double(i) * ratio
                let idx = min(maxIdx, Int(pos))
                let next = min(maxIdx, idx + 1)
                let frac = Float(pos - Double(idx))
                out.append(mono[idx] * (1 - frac) + mono[next] * frac)
            }
        }
        return out
    }

    static func extractMonoFloat(_ buffer: AVAudioPCMBuffer) -> [Float] {
        let frames = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        guard frames > 0, channels > 0 else { return [] }

        var mono = [Float](repeating: 0, count: frames)
        let invCh = 1.0 / Float(channels)
        let interleaved = buffer.format.isInterleaved

        if let floatData = buffer.floatChannelData {
            if interleaved {
                let ptr = floatData[0]
                for i in 0..<frames {
                    var acc: Float = 0
                    let base = i * channels
                    for c in 0..<channels {
                        acc += ptr[base + c]
                    }
                    mono[i] = acc * invCh
                }
            } else {
                for c in 0..<channels {
                    let ch = floatData[c]
                    for i in 0..<frames {
                        mono[i] += ch[i] * invCh
                    }
                }
            }
            return mono
        }

        if let i16Data = buffer.int16ChannelData {
            let scale = invCh / 32768.0
            if interleaved {
                let ptr = i16Data[0]
                for i in 0..<frames {
                    var acc: Float = 0
                    let base = i * channels
                    for c in 0..<channels {
                        acc += Float(ptr[base + c])
                    }
                    mono[i] = acc * scale
                }
            } else {
                for c in 0..<channels {
                    let ch = i16Data[c]
                    for i in 0..<frames {
                        mono[i] += Float(ch[i]) * scale
                    }
                }
            }
            return mono
        }

        if let i32Data = buffer.int32ChannelData {
            let scale = invCh / 2_147_483_648.0
            if interleaved {
                let ptr = i32Data[0]
                for i in 0..<frames {
                    var acc: Float = 0
                    let base = i * channels
                    for c in 0..<channels {
                        acc += Float(ptr[base + c])
                    }
                    mono[i] = acc * scale
                }
            } else {
                for c in 0..<channels {
                    let ch = i32Data[c]
                    for i in 0..<frames {
                        mono[i] += Float(ch[i]) * scale
                    }
                }
            }
            return mono
        }

        return []
    }
}

/// Stateful `AVAudioConverter`-backed resampler preserving polyphase anti-aliasing filter state
/// across consecutive microphone buffers (`RFC-64` M3.4). Downmixes multi-channel hardware audio
/// to mono `Float32` first to avoid channel-layout pitfalls on USB / Studio Display mics.
private final class StatefulMonoResampler {
    private var converter: AVAudioConverter?
    private var configuredRate: Double = 0
    private let targetFormat: AVAudioFormat

    init(targetRate: Double = 16_000) {
        self.targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: targetRate,
            channels: 1,
            interleaved: false
        )!
    }

    func resample(_ mono: [Float], sourceRate: Double) -> [Float] {
        guard !mono.isEmpty, sourceRate.isFinite, sourceRate > 0 else { return [] }
        let targetRate = targetFormat.sampleRate
        if abs(sourceRate - targetRate) < 1.0 {
            return mono
        }
        if converter == nil || abs(configuredRate - sourceRate) > 0.5 {
            guard let srcFmt = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: sourceRate,
                channels: 1,
                interleaved: false
            ), let conv = AVAudioConverter(from: srcFmt, to: targetFormat) else {
                return VoiceAudioResampler.resampleMono(mono, sourceRate: sourceRate, targetRate: targetRate)
            }
            conv.sampleRateConverterQuality = AVAudioQuality.high.rawValue
            conv.primeMethod = .none
            self.converter = conv
            self.configuredRate = sourceRate
        }
        guard let conv = converter,
              let inBuf = AVAudioPCMBuffer(pcmFormat: conv.inputFormat, frameCapacity: AVAudioFrameCount(mono.count)),
              let inPtr = inBuf.floatChannelData?[0] else {
            return VoiceAudioResampler.resampleMono(mono, sourceRate: sourceRate, targetRate: targetRate)
        }
        inBuf.frameLength = AVAudioFrameCount(mono.count)
        mono.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                inPtr.update(from: base, count: mono.count)
            }
        }
        let estFrames = max(16, Int(ceil(Double(mono.count) * (targetRate / sourceRate))) + 32)
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: AVAudioFrameCount(estFrames)) else {
            return VoiceAudioResampler.resampleMono(mono, sourceRate: sourceRate, targetRate: targetRate)
        }
        var consumed = false
        var convErr: NSError?
        let status = conv.convert(to: outBuf, error: &convErr) { _, outStatus in
            if consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return inBuf
        }
        if status == .error || convErr != nil || outBuf.frameLength == 0 {
            return VoiceAudioResampler.resampleMono(mono, sourceRate: sourceRate, targetRate: targetRate)
        }
        guard let outPtr = outBuf.floatChannelData?[0] else { return [] }
        return Array(UnsafeBufferPointer(start: outPtr, count: Int(outBuf.frameLength)))
    }

    func reset() {
        converter?.reset()
    }
}

/// Resamples realtime microphone buffers to `16 kHz` mono `f32` and either buffers pre-roll audio
/// during hold-to-talk arming (`t = 0 ms`) or streams directly to Rust without blocking.
private final class VoicePCMSink: @unchecked Sendable {
    private static let maxPreRollSamples = 16_000 // 1.0 s safety cap
    private let lock = NSLock()
    private var targetHandle: OpaquePointer?
    private var preRoll: [Float] = []
    private let resampler = StatefulMonoResampler(targetRate: ChimeVoiceController.sampleRate)

    init(handle: OpaquePointer?) {
        self.targetHandle = handle
        if handle == nil {
            self.preRoll.reserveCapacity(4_096)
        }
    }

    func consume(_ buffer: AVAudioPCMBuffer) {
        let rate = buffer.format.sampleRate
        guard rate.isFinite, rate > 0, buffer.frameLength > 0 else { return }
        let mono = VoiceAudioResampler.extractMonoFloat(buffer)

        lock.lock()
        defer { lock.unlock() }
        let resampled = resampler.resample(mono, sourceRate: rate)
        guard !resampled.isEmpty else { return }
        if let handle = targetHandle {
            Self.push(resampled, to: handle)
        } else {
            preRoll.append(contentsOf: resampled)
            if preRoll.count > Self.maxPreRollSamples {
                preRoll.removeFirst(preRoll.count - Self.maxPreRollSamples)
            }
        }
    }

    /// Promotes a pre-rolling sink into live streaming, flushing every sample captured since key-down
    /// in strict FIFO order so the first spoken syllable is never clipped.
    func promote(to handle: OpaquePointer) {
        lock.lock()
        defer { lock.unlock() }
        if !preRoll.isEmpty {
            Self.push(preRoll, to: handle)
            preRoll.removeAll(keepingCapacity: false)
        }
        targetHandle = handle
    }

    func invalidate() {
        lock.lock()
        defer { lock.unlock() }
        targetHandle = nil
        preRoll.removeAll(keepingCapacity: false)
    }

    private static func push(_ samples: [Float], to handle: OpaquePointer) {
        samples.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            chime_voice_push_pcm(handle, base, ptr.count)
        }
    }

    nonisolated static func makeTapBlock(_ sink: VoicePCMSink) -> AVAudioNodeTapBlock {
        { buffer, _ in sink.consume(buffer) }
    }
}

private enum VoiceCaptureError: LocalizedError {
    case noInputDevice
    case objcException(String)

    var errorDescription: String? {
        switch self {
        case .noInputDevice: "没有可用的麦克风输入设备"
        case .objcException(let reason): reason
        }
    }
}

/// Owns a fresh `AVAudioEngine` per recording so AirPods / USB mic switches are picked up cleanly,
/// with Objective-C `@try/@catch` guards so hardware audio faults never crash the IME daemon.
///
/// All CoreAudio HAL spin-up (`AVAudioEngine.prepare()` / `start()` / `stop()`) runs on a
/// dedicated `.userInteractive` serial queue so pressing `Fn` never stalls `@MainActor` for
/// 300-650 ms before the HUD appears.
private final class VoiceAudioCapture: @unchecked Sendable {
    private let audioQueue = DispatchQueue(label: "app.tyrchen.chime.voice.audio", qos: .userInteractive)
    private let stateLock = NSLock()
    private var generation: UInt64 = 0
    private var engine: AVAudioEngine?
    private var activeSink: VoicePCMSink?

    /// Starts microphone capture asynchronously on hotkey-down into an in-memory pre-roll buffer so
    /// CoreAudio spin-up overlaps with the hold threshold with zero `@MainActor` stall.
    func startPreRoll() {
        let gen = nextGeneration()
        audioQueue.async { [self] in
            guard currentGeneration() == gen else { return }
            // Idempotent: if an un-promoted pre-roll engine is already running, reuse it instead
            // of tearing down and rebuilding CoreAudio HAL (~200 ms stall).
            if engine != nil, activeSink != nil {
                return
            }
            try? startEngineOnQueue(handle: nil, gen: gen)
        }
    }

    /// Promotes an active pre-roll capture seamlessly into live streaming (flushing buffered audio),
    /// or starts a fresh capture on `audioQueue` without blocking `@MainActor`.
    func promoteOrStart(
        handle: OpaquePointer,
        onError: @escaping @Sendable (String) -> Void
    ) {
        let gen = currentGeneration()
        let rawAddr = UInt(bitPattern: handle)
        audioQueue.async { [self] in
            guard currentGeneration() == gen else { return }
            guard let ptr = OpaquePointer(bitPattern: rawAddr) else { return }
            if engine != nil, let sink = activeSink {
                sink.promote(to: ptr)
                return
            }
            do {
                try startEngineOnQueue(handle: ptr, gen: gen)
            } catch {
                onError(error.localizedDescription)
            }
        }
    }

    func stop() {
        _ = nextGeneration()
        audioQueue.async { [self] in
            stopOnQueue()
        }
    }

    private func nextGeneration() -> UInt64 {
        stateLock.lock()
        defer { stateLock.unlock() }
        generation &+= 1
        return generation
    }

    private func currentGeneration() -> UInt64 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return generation
    }

    private func startEngineOnQueue(handle: OpaquePointer?, gen: UInt64) throws {
        stopOnQueue()
        guard currentGeneration() == gen else { return }
        guard AVCaptureDevice.default(for: .audio) != nil else {
            throw VoiceCaptureError.noInputDevice
        }

        let engine = AVAudioEngine()
        let sink = VoicePCMSink(handle: handle)
        var startError: Error?
        var objcErr: NSError?

        let ok = chime_objc_try({
            let input = engine.inputNode
            let hwFormat = input.inputFormat(forBus: 0)
            guard hwFormat.sampleRate.isFinite, hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
                startError = VoiceCaptureError.noInputDevice
                return
            }
            // Passing `format: nil` adopts the live hardware bus format and prevents CoreAudio
            // sample-rate / channel-count mismatch `NSException`s on Bluetooth & multi-channel mics.
            input.installTap(onBus: 0, bufferSize: 1024, format: nil, block: VoicePCMSink.makeTapBlock(sink))
            engine.prepare()
            do {
                try engine.start()
            } catch {
                input.removeTap(onBus: 0)
                startError = error
            }
        }, &objcErr)

        if !ok {
            let reason = objcErr?.localizedDescription ?? "音频输入初始化异常"
            _ = chime_objc_try({
                engine.stop()
                engine.inputNode.removeTap(onBus: 0)
            }, nil)
            throw VoiceCaptureError.objcException(reason)
        }
        if let startError {
            throw startError
        }
        if currentGeneration() != gen {
            sink.invalidate()
            _ = chime_objc_try({
                engine.stop()
                engine.inputNode.removeTap(onBus: 0)
            }, nil)
            return
        }
        self.engine = engine
        self.activeSink = sink
    }

    private func stopOnQueue() {
        activeSink?.invalidate()
        activeSink = nil
        guard let engine else { return }
        _ = chime_objc_try({
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
        }, nil)
        self.engine = nil
    }
}

/// Hold-to-talk 100% offline MLX voice dictation controller.
///
/// Architecture (`clade:DES-358`):
/// - Disabled by default (`voice.enabled == false`).
/// - Runs `Qwen3-ASR-0.6B` in an isolated `Chime --voice-worker` subprocess (warm for 120s, then
///   exits to return 100% of Metal unified memory).
/// - Streams live previews inline + HUD while holding the hotkey; commits once via plain
///   `insertText(..., replacementRange: NSNotFound)` on release (zero backward replacement, zero
///   `CGEventTap` / Accessibility requirement).
@MainActor
public final class ChimeVoiceController {
    public static let shared = ChimeVoiceController()
    nonisolated static let sampleRate: Double = 16_000

    private enum Phase {
        case idle
        case arming
        case recording
        case finishing
    }

    private static let fnHoldThreshold: Duration = .milliseconds(80)
    private static let modifierHoldThreshold: Duration = .milliseconds(160)
    private static let escKeyCode: UInt16 = 0x35

    private let handle: OpaquePointer?
    private let capture = VoiceAudioCapture()
    private let decoder = JSONDecoder()

    private var phase: Phase = .idle
    private var hotkeyDown = false
    /// Prevents re-arming during the same physical key hold after a chord, cancel, or completed utterance.
    private var holdDisarmed = false
    private var activeSpec: VoiceHotkeySpec?
    /// Captures a rapid back-to-back hotkey press that arrives while the prior utterance is still
    /// in `.finishing`, so the user never has to release and press `Fn` a second time.
    private var pendingReArmSpec: VoiceHotkeySpec?
    private var finishStartedAt: CFAbsoluteTime?
    /// Counts consecutive 33 ms poll ticks where `CGEventSource` reports the hotkey up so a single
    /// macOS `Fn` flag flicker never prematurely cuts off mid-sentence recording.
    private var missedHoldPollCount = 0
    private var currentStopReason = "fn_up"
    private var armTask: Task<Void, Never>?
    private var pollTask: Task<Void, Never>?
    private struct RecentVoiceCommit {
        let controllerKey: ObjectIdentifier
        let text: String
        let utf16Length: Int
        let endLocation: Int
        let committedAt: Date
    }

    private var armedTarget: (key: ObjectIdentifier, client: IMKTextInput, caret: NSRect)?
    private var target: (key: ObjectIdentifier, client: IMKTextInput)?
    /// Active clipboard-fallback dictation session (no focused text input; copies result to pasteboard, #23).
    private var activeClipboardMode = false
    /// Active session initiated via local DistributedNotification / CLI IPC (`--voice-start`, #36).
    private var activeIpcDriven = false
    private var ipcObservers: [NSObjectProtocol] = []
    private var hasMarkedText = false
    private var lastText = ""
    private var lastReplacePrev = false
    private var activeNativeWritten = false
    private var activeSelectedText: String?
    private var activeSelectedRange: NSRange?
    private var activeCaretRect: NSRect = .zero
    private var activeExplicitRewrite = false
    private var activePrevCommit: RecentVoiceCommit?
    private var lastVoiceCommit: RecentVoiceCommit?

    private struct ActiveRewriteSession {
        let controllerKey: ObjectIdentifier
        let client: IMKTextInput
        let originalRange: NSRange
        let originalText: String
        let anchorCaret: NSRect
        var rawSpokenText: String
        var latestInstruction: String
        var latestOutput: String
        var history: [RewriteFollowUpTurn]
    }
    private var activeRewriteSession: ActiveRewriteSession?
    private var rewriteFollowUpArmed = false
    private static let tabKeyCode: UInt16 = 48
    /// Rolling finalized segments already committed during the current long dictation session.
    private var sessionCommittedText = ""
    /// RAM-only copy of the most recent completed dictation transcript (never persisted to disk)
    /// so users can recover text in 1 click if a third-party app ever ignores `insertText`.
    public private(set) var lastCompletedTranscript = ""

    public static let ipcStartNotification = Notification.Name("app.tyrchen.inputmethod.Chime.voice.start")
    public static let ipcStopNotification = Notification.Name("app.tyrchen.inputmethod.Chime.voice.stop")
    public static let ipcCancelNotification = Notification.Name("app.tyrchen.inputmethod.Chime.voice.cancel")

    private init() {
        handle = chime_voice_new()
        registerLocalVoiceIpc()
    }

    /// Registers official local IPC triggers (`--voice-start` / `--voice-stop` / `--voice-cancel`)
    /// so mouse side-button tools (Karabiner / Logi / Keychron / BetterTouchTool) can drive Chime
    /// voice dictation directly with zero modifier-key conflict (GitHub #36).
    private func registerLocalVoiceIpc() {
        let dnc = DistributedNotificationCenter.default()
        ipcObservers.append(
            dnc.addObserver(forName: Self.ipcStartNotification, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in
                    self?.handleIpcStart()
                }
            }
        )
        ipcObservers.append(
            dnc.addObserver(forName: Self.ipcStopNotification, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in
                    self?.handleIpcStop()
                }
            }
        )
        ipcObservers.append(
            dnc.addObserver(forName: Self.ipcCancelNotification, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in
                    self?.handleIpcCancel()
                }
            }
        )
    }

    public func handleIpcStart() {
        let voice = ChimeEngineBridge.shared.currentConfig.voice
        guard voice.enabled, !IsSecureEventInputEnabled() else { return }
        guard phase == .idle || phase == .arming else { return }
        cancelArming()
        activeIpcDriven = true
        let spec = VoiceHotkeySpec.spec(for: voice.hotkey)
        startRecording(spec, ipcDriven: true)
    }

    public func handleIpcStop() {
        switch phase {
        case .recording:
            finishRecording(reason: "ipc_stop")
        case .arming:
            cancelArming()
        case .idle, .finishing:
            break
        }
    }

    public func handleIpcCancel() {
        if phase != .idle {
            cancelSession()
        }
    }

    /// Classifies `(selectedText, utterance)` via the shared Rust deterministic router.
    private func shouldRouteToRewrite(selectedText: String, utterance: String, explicit: Bool) -> Bool {
        selectedText.withCString { selC in
            utterance.withCString { uttC in
                chime_classify_selection_intent(selC, uttC, explicit) == 1
            }
        }
    }

    /// Streams an offline rewrite inside `RewritePreviewPanel` without mutating the host document
    /// until the user explicitly confirms (`Enter`), guaranteeing atomic 1-step `Cmd+Z` Undo.
    private func launchRewritePreview(session: ActiveRewriteSession) {
        if RewriteManager.shouldEvictVoiceWorkerBeforeRewrite(), let handle {
            chime_voice_shutdown_worker(handle)
        }

        let panel = RewritePreviewPanel.shared
        panel.onAcceptReplace = { [weak self] finalText in
            self?.commitRewriteAtomically(finalText: finalText)
        }
        panel.onFollowUpVoice = { [weak self] in
            guard let self else { return }
            self.rewriteFollowUpArmed = true
            let hotkey = VoiceHotkeySpec.spec(for: ChimeEngineBridge.shared.currentConfig.voice.hotkey).label
            StatusToastPanel.shared.show(badge: "按住 \(hotkey) 说出微调指令", caretRect: session.anchorCaret)
        }
        panel.onInsertRawSpeech = { [weak self] in
            self?.fallbackInsertRawSpokenText()
        }
        panel.onCopy = { [weak self] finalText in
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(finalText, forType: .string)
            self?.activeRewriteSession = nil
            self?.rewriteFollowUpArmed = false
            RewritePreviewPanel.shared.dismiss()
            StatusToastPanel.shared.show(badge: "已复制改写结果", caretRect: session.anchorCaret)
        }
        panel.onCancel = { [weak self] in
            RewriteManager.shared.cancelActiveRewrite()
            self?.activeRewriteSession = nil
            self?.rewriteFollowUpArmed = false
            RewritePreviewPanel.shared.dismiss()
        }

        panel.present(
            anchor: session.anchorCaret,
            instruction: session.latestInstruction,
            statusText: "正在本地流式改写…"
        )

        let manager = RewriteManager.shared
        manager.onDelta = { [weak self] _, accumulated, tokens, tokPerSec in
            self?.activeRewriteSession?.latestOutput = accumulated
            RewritePreviewPanel.shared.updateStreaming(
                text: accumulated,
                tokensGenerated: tokens,
                tokensPerSecond: tokPerSec
            )
        }
        manager.onDone = { [weak self] _, stats in
            self?.activeRewriteSession?.latestOutput = stats.finalText
            RewritePreviewPanel.shared.markCompleted(
                finalText: stats.finalText,
                tokensGenerated: stats.tokensGenerated,
                ttftMs: stats.ttftMs,
                totalMs: stats.totalMs
            )
        }
        manager.onError = { _, message in
            RewritePreviewPanel.shared.showError(message)
        }

        _ = manager.startRewrite(
            selectedText: session.originalText,
            instruction: session.latestInstruction,
            followUpHistory: session.history
        )
    }

    private func commitRewriteAtomically(finalText: String) {
        guard let session = activeRewriteSession else {
            RewritePreviewPanel.shared.dismiss()
            return
        }
        activeRewriteSession = nil
        rewriteFollowUpArmed = false
        RewritePreviewPanel.shared.dismiss()

        let currentSel = session.client.selectedRange()
        let currentSelectedText = (currentSel.location != NSNotFound && currentSel.length > 0)
            ? session.client.attributedSubstring(from: currentSel)?.string.trimmingCharacters(in: .whitespacesAndNewlines)
            : nil

        // Three-tuple WYSIWYG safety verification: refuse to overwrite if selection moved or changed!
        if currentSel == session.originalRange && currentSelectedText == session.originalText {
            session.client.insertText(finalText, replacementRange: session.originalRange)
            ChimeEngineBridge.shared.recordVoiceCommit(controllerKey: session.controllerKey, committed: finalText)
        } else {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(finalText, forType: .string)
            StatusToastPanel.shared.show(badge: "选区已变化，改写结果已复制到剪贴板", caretRect: session.anchorCaret)
        }
    }

    private func fallbackInsertRawSpokenText() {
        guard let session = activeRewriteSession else {
            RewritePreviewPanel.shared.dismiss()
            return
        }
        RewriteManager.shared.cancelActiveRewrite()
        activeRewriteSession = nil
        rewriteFollowUpArmed = false
        RewritePreviewPanel.shared.dismiss()
        insertTextSafely(session.rawSpokenText, into: session.client)
        if session.originalText.utf16.count <= 80 {
            ChimeEngineBridge.shared.recordVoiceCorrection(
                controllerKey: session.controllerKey,
                oldText: session.originalText,
                newText: session.rawSpokenText
            )
        }
    }

    public static func hotkeyLabel(_ hotkey: String) -> String {
        VoiceHotkeySpec.spec(for: hotkey).label
    }

    public var isActive: Bool {
        phase != .idle
    }

    /// Synchronizes the idle auto-exit timeout (`0` = resident; `> 0` = seconds before unload)
    /// into `--voice-worker`.
    public func syncIdleTimeout(_ secs: UInt64) {
        if let handle {
            chime_voice_set_idle_timeout(handle, secs)
        }
    }

    /// Terminates the warm `--voice-worker` subprocess immediately (e.g. when user disables voice
    /// or cleans up local model files).
    public func shutdownWorker() {
        cancelSession()
        if let handle {
            chime_voice_shutdown_worker(handle)
        }
    }

    /// Immediately releases both `--voice-worker` and `--rewrite-worker` unified memory on demand.
    public func releaseLoadedModelsNow() {
        shutdownWorker()
        RewriteManager.shared.shutdownWorker()
    }

    // MARK: - Event intake

    public func handleFlagsChanged(keyCode: UInt16, flags: NSEvent.ModifierFlags) {
        let voice = ChimeEngineBridge.shared.currentConfig.voice
        guard voice.enabled else {
            cancelArming()
            hotkeyDown = false
            holdDisarmed = false
            return
        }
        let spec = VoiceHotkeySpec.spec(for: voice.hotkey)
        let hardwareRaw: UInt = if (flags.rawValue & VoiceHotkeySpec.allDeviceMasks) == 0 && flags.contains(spec.flag) {
            UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
        } else {
            0
        }
        let down = spec.isDown(
            keyCode: keyCode,
            flags: flags,
            hardwareRawFlags: hardwareRaw,
            previousDown: hotkeyDown
        )
        let otherHeld = spec.hasOtherChordModifiers(flags)

        if !down {
            holdDisarmed = false
        }

        switch phase {
        case .idle:
            if down && !otherHeld && !holdDisarmed {
                beginArming(spec)
            } else if down && otherHeld {
                holdDisarmed = true
            }
        case .arming:
            if !down {
                cancelArming()
            } else if otherHeld {
                holdDisarmed = true
                cancelArming()
            }
        case .recording:
            if !down {
                finishRecording(reason: "fn_up")
            }
        case .finishing:
            if down && !otherHeld {
                pendingReArmSpec = spec
            } else {
                pendingReArmSpec = nil
            }
        }
        hotkeyDown = down
    }

    /// Returns `true` when the keyDown event is consumed by active dictation.
    public func interceptKeyDown(keyCode: UInt16, flags: NSEvent.ModifierFlags) -> Bool {
        switch phase {
        case .idle:
            return false
        case .arming:
            holdDisarmed = true
            cancelArming()
            return false
        case .recording:
            if keyCode == Self.escKeyCode {
                holdDisarmed = true
                cancelSession()
            } else if keyCode == Self.tabKeyCode,
                      activeSelectedText != nil,
                      RewriteManager.shared.installedPackDirectory() != nil
            {
                activeExplicitRewrite.toggle()
                StatusToastPanel.shared.show(
                    badge: activeExplicitRewrite ? "已切换至选区改写模式" : "已切回语音直接输入",
                    caretRect: activeCaretRect
                )
            }
            return true
        case .finishing:
            if keyCode == Self.escKeyCode {
                holdDisarmed = true
                cancelSession()
                return true
            }
            guard !IsSecureEventInputEnabled(), ChimeEngineBridge.shared.currentConfig.voice.enabled else {
                cancelSession()
                return false
            }
            let latest = handle.flatMap { snapshot($0) }
            if let chunks = latest?.commit_chunks, !chunks.isEmpty {
                commitRollingChunks(chunks)
            }
            if latest?.state == "done" {
                let isReplace = latest?.replace_prev ?? false
                let isNoop = latest?.noop ?? false
                let tail = (isReplace || isNoop || !(latest?.text.isEmpty ?? true)) ? (latest?.text ?? "") : lastText
                endSession(
                    commit: tail,
                    replacePrev: isReplace,
                    noop: isNoop,
                    error: latest?.error,
                    limitReached: latest?.limit_reached ?? false,
                    debugTrace: latest?.debug
                )
                return false
            }
            // Protect in-flight final decoding (especially short <2s utterances with no live preview
            // yet) from being silently destroyed by an accidental keypress during the first 1.8s;
            // `Esc` above still cancels immediately.
            let finishingElapsed = finishStartedAt.map { CFAbsoluteTimeGetCurrent() - $0 } ?? 0
            if lastText.isEmpty && finishingElapsed < 1.8 {
                return true
            }
            endSession(
                commit: lastText,
                error: latest?.error,
                limitReached: latest?.limit_reached ?? false,
                debugTrace: latest?.debug
            )
            return false
        }
    }

    public func noteMouseDown() {
        if phase == .arming {
            holdDisarmed = true
        }
        cancelArming()
    }

    public func controllerDeactivated(_ key: ObjectIdentifier) {
        cancelArming()
        if let target, target.key == key, phase != .idle {
            // Transient focus/popover redraws in Chromium/Electron/WebViews can fire
            // `deactivateServer` while the user is STILL physically holding `Fn`. Never cut off
            // active recording mid-sentence when the physical hotkey is still held!
            if phase == .recording, let spec = activeSpec {
                let cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
                let held = NSEvent.ModifierFlags(rawValue: cgRaw)
                if spec.isDown(keyCode: 0, flags: held, hardwareRawFlags: cgRaw, previousDown: true) {
                    voiceLog.info("ignoring transient controllerDeactivated while hotkey still held")
                    return
                }
            }
            // Preserve recognized text on genuine focus loss instead of silently dropping it.
            let latest = handle.flatMap { snapshot($0) }
            if let chunks = latest?.commit_chunks, !chunks.isEmpty {
                commitRollingChunks(chunks)
            }
            let rescue = !(latest?.text.isEmpty ?? true) ? latest?.text : (lastText.isEmpty ? nil : lastText)
            if let handle {
                chime_voice_cancel(handle)
            }
            currentStopReason = "focus_lost"
            endSession(
                commit: rescue,
                error: nil,
                limitReached: latest?.limit_reached ?? false,
                debugTrace: latest?.debug
            )
        }
    }

    // MARK: - Session lifecycle

    private func beginArming(_ spec: VoiceHotkeySpec) {
        // Guard against RunLoop re-entrancy: dual-delivered `.flagsChanged` events from IMK and
        // the global monitor can arrive 1-2 ms apart while `editableVoiceClient()` pumps the
        // RunLoop during synchronous IMK Mach IPC. Setting `phase = .arming` BEFORE any IPC
        // prevents double `AVAudioEngine` spin-up/teardown and generation races in `promoteOrStart`.
        guard phase == .idle else { return }
        let voiceCfg = ChimeEngineBridge.shared.currentConfig.voice
        guard !IsSecureEventInputEnabled() else {
            voiceLog.notice("arm blocked: secure event input active")
            return
        }
        if !voiceCfg.allow_clipboard_fallback && !ChimeEngineBridge.isChimeSelectedInTIS() {
            voiceLog.notice("arm skipped: Chime not selected in TIS")
            return
        }

        phase = .arming

        // Start microphone pre-roll IMMEDIATELY at t=0 ms (BEFORE cross-process IMK/AX focus
        // probing!) so slow Electron/Codex caret checks never delay capture or clip the first
        // syllable (GitHub #36).
        if AVCaptureDevice.authorizationStatus(for: .audio) == .authorized {
            if !VoiceModelManager.shared.installed {
                VoiceModelManager.shared.refresh()
            }
            if VoiceModelManager.shared.installed {
                capture.startPreRoll()
            }
        }

        let check = ChimeEngineBridge.shared.editableVoiceClient()
        // If `Fn` was released or focus left while IMK IPC pumped the RunLoop, `cancelArming()`
        // already reset `phase` back to `.idle` — do not arm a stale timer!
        guard phase == .arming else { return }
        if let active = check.target {
            armedTarget = (active.key, active.client, active.caret)
        } else if voiceCfg.allow_clipboard_fallback || check.blockReason == "no_live_caret" {
            // Defer final target verification until threshold expiry: gives newly clicked
            // Electron/WebView editors 80–160 ms to publish a live caret without losing audio
            // (#36), or falls back cleanly to clipboard dictation when enabled (#23).
            armedTarget = nil
        } else {
            capture.stop()
            phase = .idle
            voiceLog.notice("arm skipped: non-editable target (\(check.blockReason ?? "unknown", privacy: .public))")
            return
        }

        voiceLog.notice("arming hold-to-talk for \(spec.label, privacy: .public)")

        let threshold = spec.flag == .function ? Self.fnHoldThreshold : Self.modifierHoldThreshold
        armTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: threshold)
            guard let self, !Task.isCancelled, self.phase == .arming else { return }
            self.armTask = nil
            var cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
            var held = NSEvent.ModifierFlags(rawValue: cgRaw)
            var stillDown = spec.isDown(
                keyCode: 0,
                flags: held,
                hardwareRawFlags: cgRaw,
                previousDown: true
            )
            // macOS `Fn`/Globe modifier flags can briefly flicker off for 1 frame right after press;
            // re-check once 25 ms later when no key-up `.flagsChanged` arrived before aborting.
            if !stillDown && self.hotkeyDown && spec.flag == .function {
                try? await Task.sleep(for: .milliseconds(25))
                guard !Task.isCancelled, self.phase == .arming else { return }
                cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
                held = NSEvent.ModifierFlags(rawValue: cgRaw)
                stillDown = spec.isDown(
                    keyCode: 0,
                    flags: held,
                    hardwareRawFlags: cgRaw,
                    previousDown: true
                )
            }
            let clean = !spec.hasOtherChordModifiers(held)
            guard stillDown, clean, NSEvent.pressedMouseButtons == 0 else {
                voiceLog.notice("arm aborted at threshold: cgRaw=\(cgRaw, privacy: .public) stillDown=\(stillDown, privacy: .public) clean=\(clean, privacy: .public)")
                self.capture.stop()
                self.phase = .idle
                if !stillDown {
                    self.hotkeyDown = false
                    self.holdDisarmed = false
                }
                return
            }
            self.startRecording(spec, ipcDriven: false)
        }
    }

    private func cancelArming() {
        armTask?.cancel()
        armTask = nil
        armedTarget = nil
        if phase == .arming {
            capture.stop()
            phase = .idle
        }
    }

    private func startRecording(_ spec: VoiceHotkeySpec, ipcDriven: Bool = false) {
        let config = ChimeEngineBridge.shared.currentConfig.voice
        let active: (key: ObjectIdentifier, client: IMKTextInput, caret: NSRect)?
        if let cached = armedTarget {
            active = cached
            armedTarget = nil
        } else {
            let check = ChimeEngineBridge.shared.editableVoiceClient()
            if let fresh = check.target {
                active = (fresh.key, fresh.client, fresh.caret)
            } else if config.allow_clipboard_fallback {
                active = nil
            } else {
                voiceLog.notice("startRecording skipped: \(check.blockReason ?? "guard_failed", privacy: .public)")
                capture.stop()
                activeIpcDriven = false
                phase = .idle
                return
            }
        }
        guard !IsSecureEventInputEnabled(),
              config.enabled,
              let handle
        else {
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            return
        }
        holdDisarmed = !ipcDriven

        let isClipboard = (active == nil)
        let mouse = NSEvent.mouseLocation
        let caret = active?.caret ?? NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
        if !VoiceModelManager.shared.installed {
            VoiceModelManager.shared.refresh()
        }
        guard VoiceModelManager.shared.installed else {
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "请先在「偏好设置 → 语音输入」下载离线语音模型",
                anchor: caret,
                isError: true
            )
            return
        }

        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            break
        case .notDetermined:
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "首次语音输入需要麦克风权限，授权后再次按住 \(spec.label) 说话",
                anchor: caret,
                isError: false
            )
            Task { _ = await AVCaptureDevice.requestAccess(for: .audio) }
            return
        default:
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "麦克风权限已关闭：请在「系统设置 › 隐私与安全性 › 麦克风」中允许 Chime",
                anchor: caret,
                isError: true
            )
            return
        }

        guard let exePath = Bundle.main.executableURL?.path else {
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            return
        }
        let modelDir = VoiceModelManager.shared.pack.packDirectory.path

        // Single-shot pre-speech context inspection at hotkey down (zero per-keystroke cost):
        // 1. Read up to ~200 UTF-16 chars around the caret for pre-speech document context immunity.
        // 2. Capture active selection up to 4,000 UTF-16 chars via zero-TCC IMK `selectedRange()`
        //    for both Selection-as-Replace (<= 80 chars) and offline Voice Rewrite (`DES-370 §2.2`).
        // 3. Verify whether the immediately preceding voice commit (<= 25s) is still intact right
        //    before the caret to enable pure-voice `[REPLACE]` in-place repair.
        let surroundingText: String
        let selectedText: String?
        let eligiblePrev: RecentVoiceCommit?
        if let active {
            let selRange = active.client.selectedRange()
            surroundingText = Self.readSurroundingContext(client: active.client, selection: selRange)
            selectedText = if selRange.location != NSNotFound && selRange.length > 0 && selRange.length <= 4_000 {
                active.client.attributedSubstring(from: selRange)?.string.trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                nil
            }
            activeSelectedRange = (selRange.location != NSNotFound && selRange.length > 0) ? selRange : nil
            eligiblePrev = if selectedText?.isEmpty != false,
                let recent = lastVoiceCommit,
                recent.controllerKey == active.key,
                Date().timeIntervalSince(recent.committedAt) <= 25.0,
                recent.utf16Length > 0,
                recent.utf16Length <= 160,
                Self.verifyPreviousCommitIntact(client: active.client, selection: selRange, recent: recent)
            {
                recent
            } else {
                nil
            }
        } else {
            surroundingText = ""
            selectedText = nil
            activeSelectedRange = nil
            eligiblePrev = nil
        }
        activeCaretRect = caret
        activeExplicitRewrite = !isClipboard && (rewriteFollowUpArmed || NSEvent.modifierFlags.contains(.shift))
        let prevCommitStr = eligiblePrev?.text ?? ""

        let biasPrompt = config.context_biasing
            ? ChimeEngineBridge.shared.voiceBiasPrompt(
                controllerKey: active?.key,
                surroundingText: surroundingText
            )
            : ""

        let idleSecs = config.effectiveIdleTimeoutSecs
        chime_voice_set_idle_timeout(handle, idleSecs)
        RewriteManager.shared.syncIdleTimeout(idleSecs)

        let errPtr: UnsafeMutablePointer<CChar>? = exePath.withCString { exeC in
            modelDir.withCString { dirC in
                biasPrompt.withCString { promptC in
                    prevCommitStr.withCString { prevC in
                        config.output_style.withCString { styleC in
                            chime_voice_start(
                                handle,
                                exeC,
                                dirC,
                                promptC,
                                prevC,
                                config.live_preview,
                                config.max_record_secs,
                                styleC
                            )
                        }
                    }
                }
            }
        }
        if let errPtr {
            let msg = String(cString: errPtr)
            chime_string_free(errPtr)
            voiceLog.error("chime_voice_start failed: \(msg, privacy: .public)")
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            VoiceInputPanel.shared.flash(message: "语音启动失败：\(msg)", anchor: caret, isError: true)
            return
        }

        if let active {
            ChimeEngineBridge.shared.discardCompositionForVoice(controllerKey: active.key)
            target = (active.key, active.client)
        } else {
            target = nil
        }
        CandidatePanel.shared.hide()
        StatusToastPanel.shared.hide()

        activeClipboardMode = isClipboard
        activeIpcDriven = ipcDriven
        activeSpec = spec
        activeSelectedText = (selectedText?.isEmpty == false) ? selectedText : nil
        // Pre-warm the shared `--rewrite-worker` Unix socket while the user is speaking so both
        // Pass-2 voice self-repair/ITN and 1-token Selection Intent (`COMMAND` vs `INSERT`) run
        // with zero cold-start latency and without duplicating `Qwen3-1.7B` in `--voice-worker`.
        RewriteManager.shared.warmWorkerIfAvailable()
        activePrevCommit = eligiblePrev
        activeNativeWritten = false
        hasMarkedText = false
        lastText = ""
        lastReplacePrev = false
        sessionCommittedText = ""
        phase = .recording
        voiceLog.info("voice dictation recording started (clipboard=\(isClipboard, privacy: .public), ipc=\(ipcDriven, privacy: .public))")
        // Present the HUD immediately at ~80 ms while CoreAudio promotes on `audioQueue`.
        let hudLabel = isClipboard ? "剪贴板模式" : (ipcDriven ? "本机触发" : spec.label)
        let initialLoadingModel = snapshot(handle)?.loading_model ?? false
        VoiceInputPanel.shared.present(
            anchor: caret,
            hotkeyLabel: hudLabel,
            loadingModel: initialLoadingModel
        )
        startPolling()

        capture.promoteOrStart(handle: handle) { [weak self] errMsg in
            Task { @MainActor in
                guard let self, self.phase == .recording else { return }
                voiceLog.error("AVAudioEngine start failed: \(errMsg, privacy: .public)")
                if let h = self.handle {
                    chime_voice_cancel(h)
                }
                self.endSession(commit: nil, replacePrev: false, noop: false, error: "无法打开麦克风：\(errMsg)", limitReached: false)
            }
        }
    }

    private static func readSurroundingContext(client: IMKTextInput, selection: NSRange) -> String {
        guard selection.location != NSNotFound else { return "" }
        let leftStart = max(0, selection.location - 200)
        let leftLen = selection.location - leftStart
        var combined = ""
        if leftLen > 0,
           let left = client.attributedSubstring(from: NSRange(location: leftStart, length: leftLen))?.string
        {
            combined.append(left)
        }
        let rightStart = selection.location + selection.length
        if let right = client.attributedSubstring(from: NSRange(location: rightStart, length: 60))?.string {
            if !combined.isEmpty && !right.isEmpty {
                combined.append(" ")
            }
            combined.append(right)
        }
        return combined
    }

    private static func verifyPreviousCommitIntact(
        client: IMKTextInput,
        selection: NSRange,
        recent: RecentVoiceCommit
    ) -> Bool {
        guard selection.location != NSNotFound,
              selection.length == 0,
              selection.location >= recent.utf16Length
        else {
            return false
        }
        if recent.endLocation != NSNotFound && selection.location != recent.endLocation {
            return false
        }
        let checkRange = NSRange(location: selection.location - recent.utf16Length, length: recent.utf16Length)
        guard let preceding = client.attributedSubstring(from: checkRange)?.string else {
            return false
        }
        return preceding == recent.text
    }

    private var postRollStopTask: Task<Void, Never>?

    private func finishRecording(reason: String = "fn_up") {
        guard phase == .recording else { return }
        currentStopReason = reason
        missedHoldPollCount = 0
        finishStartedAt = CFAbsoluteTimeGetCurrent()
        phase = .finishing
        // Keep microphone capture open for a 180 ms real post-roll window on key-up so trailing
        // syllables released right as Fn lifts are captured cleanly (`RFC-64` M3.4).
        postRollStopTask?.cancel()
        postRollStopTask = Task { @MainActor [weak self] in
            if reason == "fn_up" {
                try? await Task.sleep(for: .milliseconds(180))
            }
            guard let self, !Task.isCancelled, self.phase == .finishing else { return }
            self.capture.stop()
            if let handle = self.handle {
                chime_voice_stop(handle)
            }
            // Immediately wake the polling loop at 4 ms cadence instead of sleeping out the
            // remainder of the 33 ms `.recording` interval.
            self.startPolling()
        }
    }

    private func cancelSession() {
        postRollStopTask?.cancel()
        postRollStopTask = nil
        cancelArming()
        capture.stop()
        if let handle {
            chime_voice_cancel(handle)
        }
        currentStopReason = "esc_cancel"
        endSession(commit: nil, error: nil, limitReached: false)
    }

    /// Splits oversized transcripts into `<= 120`-character chunks (preferring punctuation bounds)
    /// so no macOS IMK / Electron / Chromium / WebView client ever drops an oversized XPC `insertText`.
    public nonisolated static func chunkTextForIMK(_ text: String, maxChars: Int = 120) -> [String] {
        guard text.count > maxChars else {
            return text.isEmpty ? [] : [text]
        }
        let chars = Array(text)
        var chunks: [String] = []
        var start = 0
        let breaks: Set<Character> = ["。", "！", "？", "；", "，", ".", "!", "?", ";", ",", "\n", " "]
        while start < chars.count {
            let hardEnd = min(start + maxChars, chars.count)
            if hardEnd == chars.count {
                chunks.append(String(chars[start..<hardEnd]))
                break
            }
            var split = hardEnd
            let minSearch = start + maxChars / 2
            var idx = hardEnd - 1
            while idx >= minSearch {
                if breaks.contains(chars[idx]) {
                    split = idx + 1
                    break
                }
                idx -= 1
            }
            chunks.append(String(chars[start..<split]))
            start = split
        }
        return chunks
    }

    private func joinSegment(_ existing: String, _ segment: String) -> String {
        guard !segment.isEmpty else { return existing }
        guard !existing.isEmpty else { return segment }
        let needsSpace = existing.last.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
            && segment.first.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
        return needsSpace ? "\(existing) \(segment)" : "\(existing)\(segment)"
    }

    private func insertTextSafely(_ text: String, into client: IMKTextInput) {
        let pieces = Self.chunkTextForIMK(text)
        for piece in pieces where !piece.isEmpty {
            client.insertText(piece, replacementRange: NSRange(location: NSNotFound, length: 0))
            hasMarkedText = false
        }
    }

    private func commitRollingChunks(_ chunks: [String]) {
        guard target != nil || activeClipboardMode else { return }
        let voiceCfg = ChimeEngineBridge.shared.currentConfig.voice
        for rawChunk in chunks where !rawChunk.isEmpty {
            let polished: String = if voiceCfg.output_style != "raw" {
                ChimeEngineBridge.shared.polishVoiceTranscript(
                    controllerKey: target?.key,
                    transcript: rawChunk,
                    nativeWritten: activeNativeWritten
                )
            } else {
                rawChunk
            }
            guard !polished.isEmpty else { continue }
            if let target {
                let needsLeadingSpace = !sessionCommittedText.isEmpty
                    && sessionCommittedText.last.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                    && polished.first.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                let toInsert = needsLeadingSpace ? " \(polished)" : polished
                insertTextSafely(toInsert, into: target.client)
            }
            sessionCommittedText = joinSegment(sessionCommittedText, polished)
            lastCompletedTranscript = sessionCommittedText
        }
        activePrevCommit = nil
        lastText = ""
        lastReplacePrev = false
    }

    /// Computes the minimal UTF-16 suffix edit `(dropUtf16, insertSuffix)` to transform `oldText`
    /// into `newText` without touching their shared prefix (zero flicker on untouched earlier
    /// sentences during multi-sentence `[REWRITE]`).
    public nonisolated static func minimalSuffixEdit(
        from oldText: String,
        to newText: String
    ) -> (dropUtf16: Int, insertSuffix: String) {
        let oldU16 = Array(oldText.utf16)
        let newU16 = Array(newText.utf16)
        let minLen = min(oldU16.count, newU16.count)
        var common = 0
        while common < minLen && oldU16[common] == newU16[common] {
            common += 1
        }
        // Avoid splitting a UTF-16 surrogate pair in half.
        if common > 0 && common < oldU16.count && (oldU16[common - 1] & 0xFC00) == 0xD800 {
            common -= 1
        }
        let dropUtf16 = oldU16.count - common
        let insertSuffix = String(decoding: newU16[common...], as: UTF16.self)
        return (dropUtf16, insertSuffix)
    }

    private func emitFlightRecorderLog(
        controllerKey: ObjectIdentifier?,
        stopReason: String,
        prevCommit: String,
        finalText: String,
        debugTrace: VoiceDebugTraceDTO?
    ) {
        let payload: [String: Any] = [
            "stop_reason": stopReason,
            "audio_ms": debugTrace?.audio_ms ?? 0,
            "pass1_ms": debugTrace?.pass1_ms ?? 0,
            "pass2_ms": debugTrace?.pass2_ms ?? 0,
            "pass1_draft": debugTrace?.pass1_draft ?? "",
            "rag_terms": (debugTrace?.rag_terms ?? []).joined(separator: ", "),
            "prev_commit": prevCommit,
            "pass2_raw": debugTrace?.pass2_raw ?? "",
            "final_text": finalText,
            "noop_guarded": debugTrace?.noop_guarded ?? false,
            "wav_path": debugTrace?.wav_path ?? "",
            "model_version": debugTrace?.model_version ?? "",
            "stage_trace": debugTrace?.stage_trace ?? "",
        ]
        if let data = try? JSONSerialization.data(withJSONObject: payload),
           let json = String(data: data, encoding: .utf8)
        {
            ChimeEngineBridge.shared.recordVoiceDebugEvent(
                controllerKey: controllerKey,
                payloadJSON: json
            )
        }
    }

    private func endSession(
        commit text: String?,
        replacePrev: Bool = false,
        noop: Bool = false,
        error: String?,
        limitReached: Bool,
        debugTrace: VoiceDebugTraceDTO? = nil
    ) {
        pollTask?.cancel()
        pollTask = nil
        capture.stop()
        if let handle {
            chime_voice_end(handle)
        }
        let targetKey = target?.key
        let client = target?.client
        let priorCommitted = sessionCommittedText
        let prevCommit = activePrevCommit
        let selectedBefore = activeSelectedText
        let selectedRangeBefore = activeSelectedRange
        let caretBefore = activeCaretRect
        let explicitRewrite = activeExplicitRewrite
        let nativeWritten = activeNativeWritten
        let wasClipboardMode = activeClipboardMode
        let pendingSpec = pendingReArmSpec
        let finishStart = finishStartedAt
        let stopReason = limitReached ? "limit_reached" : (error != nil ? "audio_error" : (noop ? "noop" : currentStopReason))
        pendingReArmSpec = nil
        finishStartedAt = nil
        missedHoldPollCount = 0
        currentStopReason = "fn_up"
        target = nil
        activeClipboardMode = false
        activeIpcDriven = false
        activeSpec = nil
        activePrevCommit = nil
        activeSelectedText = nil
        activeSelectedRange = nil
        activeExplicitRewrite = false
        activeNativeWritten = false
        phase = .idle
        // Never let a missed macOS `.flagsChanged` key-up leave `holdDisarmed = true` and silently
        // swallow the next `Fn` press once the physical hotkey is already released.
        let activeHotkeySpec = VoiceHotkeySpec.spec(for: ChimeEngineBridge.shared.currentConfig.voice.hotkey)
        let postCgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
        let postHeld = NSEvent.ModifierFlags(rawValue: postCgRaw)
        if !activeHotkeySpec.isDown(keyCode: 0, flags: postHeld, hardwareRawFlags: postCgRaw, previousDown: false) {
            hotkeyDown = false
            holdDisarmed = false
        }
        if let finishStart {
            let ms = Int(((CFAbsoluteTimeGetCurrent() - finishStart) * 1000.0).rounded())
            voiceLog.info("voice dictation finalized in \(ms, privacy: .public) ms (reason=\(stopReason, privacy: .public))")
        }

        // `[NOOP]`: user explicitly aborted the current draft (`算了没事` / `不用写了`).
        // Clear any temporary marked preview without inserting anything and keep `lastVoiceCommit`
        // completely intact!
        if noop && priorCommitted.isEmpty {
            emitFlightRecorderLog(
                controllerKey: targetKey,
                stopReason: "noop",
                prevCommit: prevCommit?.text ?? "",
                finalText: "",
                debugTrace: debugTrace
            )
            if let client, hasMarkedText {
                client.setMarkedText(
                    "",
                    selectionRange: NSRange(location: 0, length: 0),
                    replacementRange: NSRange(location: NSNotFound, length: 0)
                )
            }
            hasMarkedText = false
            lastText = ""
            lastReplacePrev = false
            sessionCommittedText = ""
            VoiceInputPanel.shared.dismiss()
            if let pendingSpec {
                resumePendingReArm(pendingSpec)
            }
            return
        }

        let rawCommitted = text ?? ""
        let voiceCfg = ChimeEngineBridge.shared.currentConfig.voice
        let committed: String = if !rawCommitted.isEmpty && voiceCfg.output_style != "raw" {
            ChimeEngineBridge.shared.polishVoiceTranscript(
                controllerKey: targetKey,
                transcript: rawCommitted,
                nativeWritten: nativeWritten
            )
        } else {
            rawCommitted
        }
        let loggedFinal = joinSegment(priorCommitted, committed)
        emitFlightRecorderLog(
            controllerKey: targetKey,
            stopReason: stopReason,
            prevCommit: prevCommit?.text ?? "",
            finalText: loggedFinal,
            debugTrace: debugTrace
        )

        let isInPlaceReplace = replacePrev && prevCommit != nil && priorCommitted.isEmpty
        var deletedPrevious = false

        // Offline Selected-Text Voice Rewrite (`DES-370 §2.2–2.3`):
        // Route into the non-activating floating `RewritePreviewPanel` when a Rewrite Pack is
        // installed and either (a) this is a follow-up refinement on an open preview, or (b) text
        // is selected and the deterministic Rust intent router classifies `committed` as a rewrite
        // command (strictly preserving classic Selection-as-Replace for short typo replacements!).
        if priorCommitted.isEmpty,
           !committed.isEmpty,
           RewriteManager.shared.installedPackDirectory() != nil,
           let client,
           let targetKey
        {
            if rewriteFollowUpArmed, var followUp = activeRewriteSession {
                rewriteFollowUpArmed = false
                if !followUp.latestOutput.isEmpty {
                    followUp.history.append(
                        RewriteFollowUpTurn(instruction: followUp.latestInstruction, response: followUp.latestOutput)
                    )
                }
                followUp.latestInstruction = committed
                followUp.latestOutput = ""
                followUp.rawSpokenText = committed
                activeRewriteSession = followUp
                VoiceInputPanel.shared.dismiss()
                if hasMarkedText {
                    client.setMarkedText(
                        "",
                        selectionRange: NSRange(location: 0, length: 0),
                        replacementRange: NSRange(location: NSNotFound, length: 0)
                    )
                    hasMarkedText = false
                }
                launchRewritePreview(session: followUp)
                return
            }

            if let selText = selectedBefore,
               !selText.isEmpty,
               let selRange = selectedRangeBefore,
               shouldRouteToRewrite(selectedText: selText, utterance: committed, explicit: explicitRewrite)
            {
                let session = ActiveRewriteSession(
                    controllerKey: targetKey,
                    client: client,
                    originalRange: selRange,
                    originalText: selText,
                    anchorCaret: caretBefore,
                    rawSpokenText: committed,
                    latestInstruction: committed,
                    latestOutput: "",
                    history: []
                )
                activeRewriteSession = session
                VoiceInputPanel.shared.dismiss()
                if hasMarkedText {
                    client.setMarkedText(
                        "",
                        selectionRange: NSRange(location: 0, length: 0),
                        replacementRange: NSRange(location: NSNotFound, length: 0)
                    )
                    hasMarkedText = false
                }
                launchRewritePreview(session: session)
                return
            }
        }
        rewriteFollowUpArmed = false

        if let client {
            if isInPlaceReplace, let prev = prevCommit {
                if hasMarkedText {
                    client.setMarkedText(
                        "",
                        selectionRange: NSRange(location: 0, length: 0),
                        replacementRange: NSRange(location: NSNotFound, length: 0)
                    )
                    hasMarkedText = false
                }
                let curSel = client.selectedRange()
                if curSel.location != NSNotFound && curSel.location >= prev.utf16Length {
                    let (dropUtf16, insertSuffix) = Self.minimalSuffixEdit(from: prev.text, to: committed)
                    if dropUtf16 > 0 || !insertSuffix.isEmpty {
                        let replaceRange = NSRange(
                            location: curSel.location - dropUtf16,
                            length: dropUtf16
                        )
                        client.insertText(insertSuffix, replacementRange: replaceRange)
                    }
                    ChimeEngineBridge.shared.recordVoiceCorrection(
                        controllerKey: targetKey,
                        oldText: prev.text,
                        newText: committed
                    )
                    if committed.isEmpty {
                        lastVoiceCommit = nil
                        deletedPrevious = true
                    } else {
                        lastCompletedTranscript = committed
                        let afterSel = client.selectedRange()
                        if let targetKey {
                            lastVoiceCommit = RecentVoiceCommit(
                                controllerKey: targetKey,
                                text: committed,
                                utf16Length: committed.utf16.count,
                                endLocation: afterSel.location,
                                committedAt: Date()
                            )
                        }
                    }
                } else if !committed.isEmpty {
                    // Fallback: caret moved unexpectedly; append safely without deleting.
                    insertTextSafely(committed, into: client)
                    ChimeEngineBridge.shared.recordVoiceCommit(controllerKey: targetKey, committed: committed)
                }
            } else if !committed.isEmpty {
                let needsLeadingSpace = !priorCommitted.isEmpty
                    && priorCommitted.last.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                    && committed.first.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                let toInsert = needsLeadingSpace ? " \(committed)" : committed
                insertTextSafely(toInsert, into: client)

                if let oldSel = selectedBefore, oldSel.utf16.count <= 80 {
                    ChimeEngineBridge.shared.recordVoiceCorrection(
                        controllerKey: targetKey,
                        oldText: oldSel,
                        newText: committed
                    )
                } else {
                    let full = joinSegment(priorCommitted, committed)
                    ChimeEngineBridge.shared.recordVoiceCommit(controllerKey: targetKey, committed: full)
                }

                // Scope `lastVoiceCommit` strictly to the current utterance (only concatenating
                // onto `prev` when `prev` was an incomplete mid-sentence fragment without terminal
                // punctuation, e.g. a quick pause continuation). Merging across completed sentences
                // bloats `prev_commit` with unrelated topics and can double stale text (#143/#144).
                if priorCommitted.isEmpty, let targetKey {
                    let afterSel = client.selectedRange()
                    let prevEndsSentence: Bool = {
                        guard let lastCh = prevCommit?.text.trimmingCharacters(in: .whitespacesAndNewlines).last else {
                            return true
                        }
                        return "。？！.?!".contains(lastCh)
                    }()
                    let rollingText: String = if let prev = prevCommit,
                        selectedBefore == nil,
                        !prevEndsSentence,
                        prev.utf16Length + committed.utf16.count <= 120
                    {
                        prev.text + committed
                    } else {
                        committed
                    }
                    if rollingText.utf16.count <= 160 {
                        lastVoiceCommit = RecentVoiceCommit(
                            controllerKey: targetKey,
                            text: rollingText,
                            utf16Length: rollingText.utf16.count,
                            endLocation: afterSel.location,
                            committedAt: Date()
                        )
                    } else {
                        lastVoiceCommit = nil
                    }
                } else {
                    lastVoiceCommit = nil
                }
            } else if hasMarkedText {
                client.setMarkedText(
                    "",
                    selectionRange: NSRange(location: 0, length: 0),
                    replacementRange: NSRange(location: NSNotFound, length: 0)
                )
            }
        }

        let fullTranscript = isInPlaceReplace ? committed : joinSegment(priorCommitted, committed)
        var copiedToClipboard = false
        if wasClipboardMode && client == nil && !fullTranscript.isEmpty {
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(fullTranscript, forType: .string)
            ChimeEngineBridge.shared.recordVoiceCommit(controllerKey: nil, committed: fullTranscript)
            copiedToClipboard = true
        }
        if !fullTranscript.isEmpty {
            lastCompletedTranscript = fullTranscript
        }
        hasMarkedText = false
        lastText = ""
        lastReplacePrev = false
        sessionCommittedText = ""

        if let error {
            let suffix = fullTranscript.isEmpty ? "" : "（已识别内容已自动保留）"
            VoiceInputPanel.shared.flash(message: "语音识别出错：\(error)\(suffix)", anchor: nil, isError: true)
        } else if copiedToClipboard {
            VoiceInputPanel.shared.flash(
                message: "已复制到剪贴板（\(fullTranscript.count) 字）",
                anchor: caretBefore,
                isError: false
            )
        } else if limitReached {
            VoiceInputPanel.shared.flash(
                message: fullTranscript.isEmpty ? "已达单次录音上限" : "已达单次录音上限，全部内容已自动上屏",
                anchor: nil,
                isError: false
            )
        } else if deletedPrevious {
            VoiceInputPanel.shared.flash(message: "已撤回上一句", anchor: nil, isError: false)
        } else if text != nil && fullTranscript.isEmpty && !isInPlaceReplace {
            VoiceInputPanel.shared.flash(message: "未检测到清晰语音", anchor: nil, isError: false)
        } else {
            VoiceInputPanel.shared.dismiss()
        }
        // Always honor a queued back-to-back `Fn` press even when the previous utterance flashed
        // a brief status banner (e.g. "未检测到清晰语音").
        if let pendingSpec {
            resumePendingReArm(pendingSpec)
        }
    }

    private func resumePendingReArm(_ spec: VoiceHotkeySpec) {
        let cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
        let held = NSEvent.ModifierFlags(rawValue: cgRaw)
        let stillDown = spec.isDown(keyCode: 0, flags: held, hardwareRawFlags: cgRaw, previousDown: true)
        if stillDown && !spec.hasOtherChordModifiers(held) && NSEvent.pressedMouseButtons == 0 {
            holdDisarmed = false
            beginArming(spec)
        }
    }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                let intervalMs = self?.phase == .finishing ? 4 : 33
                try? await Task.sleep(for: .milliseconds(intervalMs))
                guard let self, !Task.isCancelled else { return }
                if !self.tick() {
                    return
                }
            }
        }
    }

    private func tick() -> Bool {
        guard !IsSecureEventInputEnabled(), ChimeEngineBridge.shared.currentConfig.voice.enabled else {
            cancelSession()
            return false
        }
        guard let handle, let snap = snapshot(handle) else {
            endSession(commit: lastText.isEmpty ? nil : lastText, error: nil, limitReached: false)
            return false
        }
        // Immediately commit any finalized rolling 12–16 s segments so long dictations never
        // accumulate fragile giant `markedText` buffers and can never lose completed paragraphs.
        if let chunks = snap.commit_chunks, !chunks.isEmpty {
            commitRollingChunks(chunks)
        }
        // Safety net if key-up event was missed by client app — require 3 consecutive missed
        // 33 ms polls (~100 ms) so a single macOS `Fn`/Globe modifier flag flicker never cuts off
        // recording mid-sentence while the user is still holding `Fn`.
        if phase == .recording, !activeIpcDriven, let spec = activeSpec {
            let cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
            let held = NSEvent.ModifierFlags(rawValue: cgRaw)
            if spec.isDown(keyCode: 0, flags: held, hardwareRawFlags: cgRaw, previousDown: true) {
                missedHoldPollCount = 0
            } else {
                missedHoldPollCount += 1
                if missedHoldPollCount >= 3 {
                    hotkeyDown = false
                    holdDisarmed = false
                    finishRecording(reason: "poll_fn_up")
                }
            }
        }
        if phase == .recording && snap.state == "finishing" {
            capture.stop()
            phase = .finishing
        }

        if let nativeW = snap.native_written {
            activeNativeWritten = nativeW
        }
        let isReplace = snap.replace_prev ?? false
        let isNoop = snap.noop ?? false

        switch snap.state {
        case "done":
            let finalTail = (isReplace || isNoop || !snap.text.isEmpty) ? snap.text : lastText
            endSession(
                commit: finalTail,
                replacePrev: isReplace,
                noop: isNoop,
                error: snap.error,
                limitReached: snap.limit_reached,
                debugTrace: snap.debug
            )
            return false
        case "cancelled":
            endSession(commit: nil, replacePrev: false, noop: false, error: nil, limitReached: false)
            return false
        default:
            break
        }

        if snap.text != lastText || isReplace != lastReplacePrev {
            lastText = snap.text
            lastReplacePrev = isReplace
            if isReplace {
                // Never insert replacement text as trailing inline markedText after `prev`;
                // display a clean in-place revision preview in the floating HUD instead.
                if hasMarkedText, let client = target?.client {
                    client.setMarkedText(
                        "",
                        selectionRange: NSRange(location: 0, length: 0),
                        replacementRange: NSRange(location: NSNotFound, length: 0)
                    )
                    hasMarkedText = false
                }
            } else {
                showInlinePreview(snap.text)
            }
        }

        let hudText: String = if isReplace {
            snap.text.isEmpty ? "修正上一句：（撤回）" : "修正上一句：\(snap.text)"
        } else {
            joinSegment(sessionCommittedText, snap.text)
        }
        let activeHudLabel = activeClipboardMode ? "剪贴板模式" : (activeIpcDriven ? "本机触发" : (activeSpec?.label ?? "右 ⌥"))
        VoiceInputPanel.shared.update(
            text: hudText,
            level: snap.level,
            elapsedMs: snap.elapsed_ms,
            hotkeyLabel: activeHudLabel,
            errorMessage: snap.error.map { "⚠︎ \($0)" },
            listening: phase == .recording,
            loadingModel: snap.loading_model ?? false
        )
        return true
    }

    private func showInlinePreview(_ text: String) {
        guard ChimeEngineBridge.shared.currentConfig.voice.live_preview,
              let client = target?.client
        else {
            return
        }
        client.setMarkedText(
            text,
            selectionRange: NSRange(location: text.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0)
        )
        hasMarkedText = !text.isEmpty
    }

    private func snapshot(_ handle: OpaquePointer) -> VoiceSnapshotDTO? {
        guard let ptr = chime_voice_snapshot(handle) else { return nil }
        defer { chime_string_free(ptr) }
        return try? decoder.decode(VoiceSnapshotDTO.self, from: Data(String(cString: ptr).utf8))
    }
}
