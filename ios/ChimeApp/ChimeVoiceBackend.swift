import Foundation
import os
#if canImport(ChimeVoice)
import ChimeVoice
#endif

/// Result of a single in-process offline voice transcription pass.
public struct VoiceTranscriptionResult: Sendable {
    public let text: String
    public let elapsedMs: UInt64
    public let audioMs: UInt64
    public let error: String?
}

/// Clean Swift abstraction over the on-device offline ASR engine (`DES-359 §5.1`).
///
/// Allows `Chime.app` to compile cleanly on both iOS Simulator and physical iPhone regardless of
/// whether `ChimeVoice.xcframework` (`mlx-rs` / Metal GPU) is linked for the target architecture.
public protocol ChimeVoiceBackend: Sendable {
    var backendName: String { get }
    var isNativeInferenceAvailable: Bool { get }
    var diagnosticStatus: String { get }

    func loadModel(at directory: URL) async throws
    func setCPUMode(_ useCPU: Bool) async
    /// Thread-safe, strictly ordered synchronous PCM append safe to call directly from CoreAudio taps.
    nonisolated func pushPCMSync(_ samples: [Float])
    func resetAudio() async
    func flush(systemPrompt: String, outputStyle: String) async -> VoiceTranscriptionResult
    func unload() async
}

public enum ChimeVoiceBackendError: LocalizedError {
    case missingModelFiles(String)
    case modelLoadFailed(String)
    case backendUnavailable(String)

    public var errorDescription: String? {
        switch self {
        case .missingModelFiles(let detail):
            return "离线语音模型文件不完整：\(detail)"
        case .modelLoadFailed(let detail):
            return "加载离线语音模型失败：\(detail)"
        case .backendUnavailable(let detail):
            return detail
        }
    }
}

#if canImport(ChimeVoice)
/// In-process MLX Metal `Qwen3-ASR-0.6B` backend (physical iPhone with `ChimeVoice.xcframework`).
public actor MLXInProcessVoiceBackend: ChimeVoiceBackend {
    public nonisolated let backendName = "MLX Metal (Qwen3-ASR-0.6B a4e8d4)"
    public nonisolated let isNativeInferenceAvailable = true
    public nonisolated let diagnosticStatus = "就绪（进程内 Metal GPU 推理，零子进程）"

    private struct SendableHandle: @unchecked Sendable {
        let ptr: OpaquePointer
    }
    private final class HandleBox: @unchecked Sendable {
        var handle: SendableHandle?
    }
    private let handleLock = OSAllocatedUnfairLock(initialState: HandleBox())
    private var loadedDir: URL?

    private struct FFIResult: Decodable {
        let text: String
        let elapsed_ms: UInt64
        let audio_ms: UInt64
        let error: String?
    }

    public init() {}

    deinit {
        let existing = handleLock.withLock { box -> SendableHandle? in
            let h = box.handle
            box.handle = nil
            return h
        }
        if let existing {
            chime_voice_inprocess_destroy(existing.ptr)
        }
    }

    public func loadModel(at directory: URL) async throws {
        let isLoaded = handleLock.withLock { $0.handle != nil }
        if loadedDir == directory, isLoaded {
            return
        }
        for file in ["model.safetensors", "voice_config.json", "vocab.json", "merges.txt"] {
            if !FileManager.default.fileExists(atPath: directory.appendingPathComponent(file).path) {
                throw ChimeVoiceBackendError.missingModelFiles(file)
            }
        }
        let oldHandle = handleLock.withLock { box -> SendableHandle? in
            let h = box.handle
            box.handle = nil
            return h
        }
        if let oldHandle {
            chime_voice_inprocess_destroy(oldHandle.ptr)
            loadedDir = nil
        }
        let created: OpaquePointer? = directory.path.withCString { ptr in
            chime_voice_inprocess_create(ptr)
        }
        guard let created else {
            var detail = directory.lastPathComponent
            if let errPtr = chime_voice_inprocess_last_error() {
                defer { chime_string_free(errPtr) }
                let msg = String(cString: errPtr)
                if !msg.isEmpty {
                    detail = msg
                }
            }
            throw ChimeVoiceBackendError.modelLoadFailed(detail)
        }
        let wrapped = SendableHandle(ptr: created)
        handleLock.withLock { $0.handle = wrapped }
        self.loadedDir = directory
    }

    public func setCPUMode(_ useCPU: Bool) async {
        _ = chime_voice_inprocess_set_cpu_mode(useCPU)
    }

    public nonisolated func pushPCMSync(_ samples: [Float]) {
        guard !samples.isEmpty else { return }
        handleLock.withLock { box in
            guard let handle = box.handle else { return }
            samples.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                chime_voice_inprocess_push_pcm(handle.ptr, base, buf.count)
            }
        }
    }

    public func resetAudio() async {
        handleLock.withLock { box in
            if let handle = box.handle {
                chime_voice_inprocess_reset(handle.ptr)
            }
        }
    }

    public func flush(systemPrompt: String, outputStyle: String) async -> VoiceTranscriptionResult {
        guard let handle = handleLock.withLock({ $0.handle }) else {
            return VoiceTranscriptionResult(
                text: "",
                elapsedMs: 0,
                audioMs: 0,
                error: "语音模型尚未加载"
            )
        }
        let rawPtr: UnsafeMutablePointer<CChar>? = systemPrompt.withCString { promptPtr in
            outputStyle.withCString { stylePtr in
                chime_voice_inprocess_flush(handle.ptr, promptPtr, stylePtr)
            }
        }
        guard let rawPtr else {
            return VoiceTranscriptionResult(
                text: "",
                elapsedMs: 0,
                audioMs: 0,
                error: "推理返回空结果"
            )
        }
        defer { chime_string_free(rawPtr) }
        guard let data = String(cString: rawPtr).data(using: .utf8),
              let parsed = try? JSONDecoder().decode(FFIResult.self, from: data)
        else {
            return VoiceTranscriptionResult(
                text: "",
                elapsedMs: 0,
                audioMs: 0,
                error: "解析语音识别 JSON 失败"
            )
        }
        return VoiceTranscriptionResult(
            text: parsed.text,
            elapsedMs: parsed.elapsed_ms,
            audioMs: parsed.audio_ms,
            error: parsed.error
        )
    }

    public func unload() async {
        let oldHandle = handleLock.withLock { box -> SendableHandle? in
            let h = box.handle
            box.handle = nil
            return h
        }
        if let oldHandle {
            chime_voice_inprocess_destroy(oldHandle.ptr)
            self.loadedDir = nil
        }
    }
}
#endif

/// Clean diagnostic backend used in iOS Simulator or builds without `ChimeVoice.xcframework`.
/// Still captures real 16 kHz mono PCM via `AVAudioEngine` and exercises the full App Group
/// `voice-handoff.json` + Darwin Notification pipeline!
public actor DiagnosticVoiceBackend: ChimeVoiceBackend {
    public nonisolated let backendName: String
    public nonisolated let isNativeInferenceAvailable = false
    public nonisolated let diagnosticStatus: String

    private let sampleCountLock = OSAllocatedUnfairLock(initialState: 0)

    public init() {
        #if targetEnvironment(simulator)
        self.backendName = "iOS 模拟器诊断后端"
        self.diagnosticStatus = "iOS 模拟器不支持 MLX Metal GPU 推理；已就绪验证录音与 App Group 跨进程回填链路。"
        #else
        self.backendName = "待链接 ChimeVoice.xcframework"
        self.diagnosticStatus = "当前构建未链接 MLX iOS Metal 语音库（上游 mlx-sys v0.7.0 CMake 仅配置 macosx SDK）；录音与 App Group 回填链路已就绪。"
        #endif
    }

    public func loadModel(at directory: URL) async throws {
        // Non-blocking check in diagnostic mode so Simulator testing never fails.
        _ = directory
    }

    public func setCPUMode(_ useCPU: Bool) async {
        _ = useCPU
    }

    public nonisolated func pushPCMSync(_ samples: [Float]) {
        sampleCountLock.withLock { $0 += samples.count }
    }

    public func resetAudio() async {
        sampleCountLock.withLock { $0 = 0 }
    }

    public func flush(systemPrompt: String, outputStyle: String) async -> VoiceTranscriptionResult {
        let count = sampleCountLock.withLock { c -> Int in
            let prev = c
            c = 0
            return prev
        }
        let audioMs = UInt64(count) * 1000 / 16_000
        return VoiceTranscriptionResult(
            text: "",
            elapsedMs: 0,
            audioMs: audioMs,
            error: diagnosticStatus
        )
    }

    public func unload() async {
        sampleCountLock.withLock { $0 = 0 }
    }
}

public enum ChimeVoiceBackendFactory {
    /// Shared process-wide backend instance so the loaded MLX Metal weights remain warm across
    /// repeated `chime://dictate` sessions (0 ms reload overhead on subsequent dictations).
    public static let shared: any ChimeVoiceBackend = makeDefault()

    public static func makeDefault() -> any ChimeVoiceBackend {
        #if canImport(ChimeVoice)
        return MLXInProcessVoiceBackend()
        #else
        return DiagnosticVoiceBackend()
        #endif
    }
}
