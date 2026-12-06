import AppKit
import CryptoKit
import Foundation

/// Reusable zero-telemetry downloader backed by `URLSessionDownloadDelegate` that streams live
/// byte-level progress (`0.0...1.0`) and supports immediate Swift `Task` cancellation.
final class ChimeProgressDownloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private let destinationURL: URL
    private let fallbackTotalBytes: Int64
    private let onProgress: @Sendable (Int64, Int64) -> Void
    private var continuation: CheckedContinuation<URLResponse, Error>?
    private var lastReportTime: CFAbsoluteTime = 0
    private var activeTask: URLSessionDownloadTask?

    private init(
        destinationURL: URL,
        fallbackTotalBytes: Int64,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) {
        self.destinationURL = destinationURL
        self.fallbackTotalBytes = fallbackTotalBytes
        self.onProgress = onProgress
    }

    static func download(
        from url: URL,
        to destinationURL: URL,
        fallbackTotalBytes: UInt64? = nil,
        timeoutSeconds: TimeInterval = 1800,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) async throws -> URLResponse {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.httpShouldSetCookies = false
        cfg.httpCookieAcceptPolicy = .never
        cfg.urlCredentialStorage = nil
        cfg.urlCache = nil
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.timeoutIntervalForRequest = 30
        cfg.timeoutIntervalForResource = timeoutSeconds
        ChimeNetworkProxy.apply(to: cfg)

        let expected = fallbackTotalBytes.map { Int64(min($0, UInt64(Int64.max))) } ?? 0
        let delegate = ChimeProgressDownloader(
            destinationURL: destinationURL,
            fallbackTotalBytes: expected,
            onProgress: onProgress
        )
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        defer { session.invalidateAndCancel() }

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                delegate.lock.lock()
                if Task.isCancelled {
                    delegate.lock.unlock()
                    cont.resume(throwing: CancellationError())
                    return
                }
                delegate.continuation = cont
                let task = session.downloadTask(with: url)
                delegate.activeTask = task
                delegate.lock.unlock()
                task.resume()
            }
        } onCancel: {
            delegate.lock.lock()
            let task = delegate.activeTask
            delegate.lock.unlock()
            task?.cancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let now = CFAbsoluteTimeGetCurrent()
        lock.lock()
        let shouldReport = (now - lastReportTime) >= 0.08
            || (totalBytesExpectedToWrite > 0 && totalBytesWritten >= totalBytesExpectedToWrite)
        if shouldReport {
            lastReportTime = now
        }
        lock.unlock()
        guard shouldReport else { return }
        let total = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : fallbackTotalBytes
        onProgress(totalBytesWritten, total)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let fm = FileManager.default
        do {
            try? fm.removeItem(at: destinationURL)
            try fm.moveItem(at: location, to: destinationURL)
            let response = downloadTask.response ?? URLResponse(
                url: downloadTask.originalRequest?.url ?? destinationURL,
                mimeType: nil,
                expectedContentLength: -1,
                textEncodingName: nil
            )
            resumeOnce(.success(response))
        } catch {
            resumeOnce(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error {
            resumeOnce(.failure(error))
        } else {
            resumeOnce(.failure(URLError(.unknown)))
        }
    }

    private func resumeOnce(_ result: Result<URLResponse, Error>) {
        lock.lock()
        let cont = continuation
        continuation = nil
        activeTask = nil
        lock.unlock()
        cont?.resume(with: result)
    }
}

/// Selectable offline MLX voice model quality tier on macOS (`Standard 0.6B` vs `Pro 1.7B`).
public enum VoiceModelTier: String, CaseIterable, Identifiable, Codable, Sendable {
    case standard
    case pro

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .standard: return "标准轻量 0.6B（推荐默认 · 约 470 MB）"
        case .pro: return "Pro 旗舰 1.7B（极致中英混说精度 · 约 1.16 GB）"
        }
    }

    public var shortName: String {
        switch self {
        case .standard: return "标准 0.6B"
        case .pro: return "Pro 1.7B"
        }
    }

    public var approxSizeText: String {
        switch self {
        case .standard: return "约 470 MB"
        case .pro: return "约 1.16 GB"
        }
    }

    public var defaultArchiveName: String {
        switch self {
        case .standard: return "chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip"
        case .pro: return "chime-voice-pro-1.7b-a4e8d4-g64.zip"
        }
    }
}

/// On-demand offline MLX voice model pack descriptor (`Qwen3-ASR-0.6B` / `Pro 1.7B`).
public struct VoiceModelPack: Sendable {
    public static let defaultPackId = "qwen3-asr-0.6b-a4e8d4-g64"
    public static let defaultDisplayName = "Qwen3-ASR 离线中英双语语音引擎"
    public static let approxDownloadSizeText = "约 470 MB"
    public static let requiredFiles = [
        "model.safetensors",
        "voice_config.json",
        "vocab.json",
        "merges.txt"
    ]
    public static let editTaggerRequiredFiles = [
        "model.safetensors",
        "config.json",
        "vocab.json",
        "merges.txt"
    ]

    public let rootDirectory: URL
    public let packDirectory: URL
    public let editTaggerDirectory: URL

    public init(rootDirectory: URL, packId: String = VoiceModelPack.defaultPackId) {
        self.rootDirectory = rootDirectory
        self.packDirectory = rootDirectory.appendingPathComponent(packId, isDirectory: true)
        self.editTaggerDirectory = rootDirectory.appendingPathComponent("edit_tagger", isDirectory: true)
    }

    private struct VersionMeta: Codable {
        let version: String
        let tier: String?
    }

    private struct PartialVoiceConfig: Decodable {
        struct TextConfig: Decodable {
            let hidden_size: Int?
            let vocab_size: Int?
        }
        struct QuantConfig: Decodable {
            let decoder_bits: Int?
        }
        let text: TextConfig?
        let quantization: QuantConfig?
    }

    public var isInstalled: Bool {
        Self.isValidPackDirectory(packDirectory)
    }

    /// Installed semantic version of the local voice model pack (`nil` if not installed).
    public var installedVersion: String? {
        guard isInstalled else { return nil }
        let metaURL = packDirectory.appendingPathComponent("version.json")
        if let data = try? Data(contentsOf: metaURL),
           let meta = try? JSONDecoder().decode(VersionMeta.self, from: data),
           !meta.version.isEmpty
        {
            return meta.version
        }
        return "0.19.0"
    }

    /// Detects whether the locally installed pack is `Pro 1.7B` or `Standard 0.6B`.
    public var installedTier: VoiceModelTier {
        guard isInstalled else { return .standard }
        let metaURL = packDirectory.appendingPathComponent("version.json")
        if let data = try? Data(contentsOf: metaURL),
           let meta = try? JSONDecoder().decode(VersionMeta.self, from: data),
           let t = meta.tier,
           let parsed = VoiceModelTier(rawValue: t)
        {
            return parsed
        }
        let cfgURL = packDirectory.appendingPathComponent("voice_config.json")
        if let data = try? Data(contentsOf: cfgURL),
           let cfg = try? JSONDecoder().decode(PartialVoiceConfig.self, from: data),
           (cfg.text?.hidden_size ?? 1024) >= 2048
        {
            return .pro
        }
        return .standard
    }

    public var installedDecoderBits: Int? {
        guard isInstalled else { return nil }
        let cfgURL = packDirectory.appendingPathComponent("voice_config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let cfg = try? JSONDecoder().decode(PartialVoiceConfig.self, from: data)
        else { return nil }
        return cfg.quantization?.decoder_bits
    }

    public func writeInstalledVersion(_ version: String, tier: VoiceModelTier = .standard) {
        if let data = try? JSONEncoder().encode(VersionMeta(version: version, tier: tier.rawValue)) {
            try? data.write(to: packDirectory.appendingPathComponent("version.json"), options: .atomic)
        }
    }

    public static func isValidPackDirectory(_ dir: URL) -> Bool {
        requiredFiles.allSatisfy { name in
            let url = dir.appendingPathComponent(name)
            let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            return vals?.isRegularFile == true && (vals?.fileSize ?? 0) > 0
        }
    }

    public static func isValidEditTaggerDirectory(_ dir: URL) -> Bool {
        editTaggerRequiredFiles.allSatisfy { name in
            let url = dir.appendingPathComponent(name)
            let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            return vals?.isRegularFile == true && (vals?.fileSize ?? 0) > 0
        }
    }

    public var isEditTaggerInstalled: Bool {
        Self.isValidEditTaggerDirectory(editTaggerDirectory)
    }

    public var editTaggerInstalledVersion: String? {
        guard isEditTaggerInstalled else { return nil }
        let metaURL = editTaggerDirectory.appendingPathComponent("version.json")
        if let data = try? Data(contentsOf: metaURL),
           let meta = try? JSONDecoder().decode(VersionMeta.self, from: data),
           !meta.version.isEmpty
        {
            return meta.version
        }
        return "0.25.0"
    }

    public func writeEditTaggerVersion(_ version: String) {
        if let data = try? JSONEncoder().encode(VersionMeta(version: version, tier: "edit_tagger")) {
            try? data.write(to: editTaggerDirectory.appendingPathComponent("version.json"), options: .atomic)
        }
    }

    public var adaptersDirectory: URL {
        packDirectory.appendingPathComponent("adapters", isDirectory: true)
    }

    public var personalAdapterEnabledURL: URL {
        adaptersDirectory.appendingPathComponent("99_personal.safetensors")
    }

    public var personalAdapterDisabledURL: URL {
        adaptersDirectory.appendingPathComponent("99_personal.safetensors.disabled")
    }

    /// Number of active `.safetensors` adapters mounted on top of the frozen voice base pack.
    public var activeExternalAdapterCount: Int {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: adaptersDirectory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        return entries.filter { $0.pathExtension == "safetensors" }.count
    }

    public var personalAdapterState: (installed: Bool, enabled: Bool, bytes: UInt64) {
        let fm = FileManager.default
        if let vals = try? personalAdapterEnabledURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
           vals.isRegularFile == true
        {
            return (true, true, UInt64(max(0, vals.fileSize ?? 0)))
        }
        if let vals = try? personalAdapterDisabledURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
           vals.isRegularFile == true
        {
            return (true, false, UInt64(max(0, vals.fileSize ?? 0)))
        }
        _ = fm
        return (false, false, 0)
    }

    public func togglePersonalAdapter() throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: personalAdapterEnabledURL.path) {
            try? fm.removeItem(at: personalAdapterDisabledURL)
            try fm.moveItem(at: personalAdapterEnabledURL, to: personalAdapterDisabledURL)
        } else if fm.fileExists(atPath: personalAdapterDisabledURL.path) {
            try? fm.removeItem(at: personalAdapterEnabledURL)
            try fm.moveItem(at: personalAdapterDisabledURL, to: personalAdapterEnabledURL)
        }
    }

    public func removePersonalAdapter() throws {
        let fm = FileManager.default
        for url in [
            personalAdapterEnabledURL,
            personalAdapterDisabledURL,
            adaptersDirectory.appendingPathComponent("99_personal.json"),
        ] {
            if fm.fileExists(atPath: url.path) {
                try fm.removeItem(at: url)
            }
        }
    }

    /// Total bytes occupied under `voice-models/` (including any staging leftovers or imported packs).
    public var totalDiskUsageBytes: UInt64 {
        Self.directorySizeBytes(rootDirectory)
    }

    public static func directorySizeBytes(_ dir: URL) -> UInt64 {
        guard let enumerator = FileManager.default.enumerator(
            at: dir,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        var total: UInt64 = 0
        for case let fileURL as URL in enumerator {
            if let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
               vals.isRegularFile == true,
               let size = vals.fileSize,
               size > 0
            {
                total += UInt64(size)
            }
        }
        return total
    }

    public static func formatByteCount(_ bytes: UInt64) -> String {
        if bytes == 0 {
            return "0 MB"
        }
        let mb = Double(bytes) / 1_000_000.0
        if mb >= 1000.0 {
            return String(format: "%.2f GB", mb / 1000.0)
        }
        return String(format: "%.1f MB", mb)
    }

    /// Removes the entire `voice-models/` root directory so disabling voice reclaims 100% of disk.
    public func removeAll() throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: rootDirectory.path) {
            try fm.removeItem(at: rootDirectory)
        }
    }

    /// Atomically installs a verified local directory containing the 4 pack files.
    public func installFromLocalDirectory(_ sourceDir: URL) throws {
        guard Self.isValidPackDirectory(sourceDir) else {
            throw NSError(
                domain: "ChimeVoice",
                code: 10,
                userInfo: [NSLocalizedDescriptionKey: "所选目录缺少必需的语音模型文件（model.safetensors / voice_config.json / vocab.json / merges.txt）。"]
            )
        }
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        let staging = rootDirectory.appendingPathComponent(".import-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        for name in Self.requiredFiles {
            try fm.copyItem(
                at: sourceDir.appendingPathComponent(name),
                to: staging.appendingPathComponent(name)
            )
        }
        if fm.fileExists(atPath: packDirectory.path) {
            try fm.removeItem(at: packDirectory)
        }
        try fm.moveItem(at: staging, to: packDirectory)
    }

    /// Downloads a `.zip` voice pack with zero cookies, streams byte-level progress (`0.0...1.0`),
    /// verifies optional SHA-256, unpacks on the same filesystem, verifies all required files, and
    /// publishes atomically.
    public func downloadArchive(
        from archiveURL: URL,
        expectedSha256: String?,
        expectedBytes: UInt64? = nil,
        progress: @escaping @Sendable (String, Double?) async -> Void
    ) async throws {
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)

        let tmpZip = rootDirectory.appendingPathComponent(".download-\(UUID().uuidString).zip")
        defer { try? fm.removeItem(at: tmpZip) }

        await progress("正在连接下载源获取 \(Self.defaultDisplayName)…", 0.0)
        final class ProgressGate: @unchecked Sendable {
            private let lock = NSLock()
            private var open = true
            func close() {
                lock.lock()
                open = false
                lock.unlock()
            }
            var isOpen: Bool {
                lock.lock()
                defer { lock.unlock() }
                return open
            }
        }
        let gate = ProgressGate()
        let response = try await ChimeProgressDownloader.download(
            from: archiveURL,
            to: tmpZip,
            fallbackTotalBytes: expectedBytes,
            timeoutSeconds: 1800
        ) { written, total in
            let writtenMB = Double(written) / 1_000_000.0
            let msg: String
            let frac: Double?
            if total > 0 {
                let totalMB = Double(total) / 1_000_000.0
                let f = min(1.0, max(0.0, Double(written) / Double(total)))
                let pct = Int((f * 100.0).rounded())
                msg = String(format: "正在下载离线语音模型：%.1f / %.1f MB (%d%%)", writtenMB, totalMB, pct)
                frac = f
            } else {
                msg = String(format: "正在下载离线语音模型：%.1f MB…", writtenMB)
                frac = nil
            }
            Task {
                guard gate.isOpen else { return }
                await progress(msg, frac)
            }
        }
        gate.close()

        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            throw NSError(
                domain: "ChimeVoice",
                code: 11,
                userInfo: [NSLocalizedDescriptionKey: "语音模型下载失败（HTTP \(status)），请稍后重试或选择本地目录导入。"]
            )
        }
        try Task.checkCancellation()

        if let expected = expectedSha256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !expected.isEmpty
        {
            await progress("下载完成，正在校验 SHA-256 完整性签名…", nil)
            let actual = try Self.sha256Hex(of: tmpZip)
            guard actual == expected else {
                throw NSError(
                    domain: "ChimeVoice",
                    code: 12,
                    userInfo: [NSLocalizedDescriptionKey: "安全拦截：语音模型 SHA-256 校验失败，已中止安装。"]
                )
            }
        }
        try Task.checkCancellation()

        let staging = rootDirectory.appendingPathComponent(".partial-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        await progress("校验通过，正在解压离线语音模型到本地…", nil)
        let ditto = Process()
        ditto.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        ditto.arguments = ["-x", "-k", tmpZip.path, staging.path]
        try ditto.run()
        ditto.waitUntilExit()
        guard ditto.terminationStatus == 0 else {
            throw NSError(
                domain: "ChimeVoice",
                code: 13,
                userInfo: [NSLocalizedDescriptionKey: "解压语音模型归档失败。"]
            )
        }
        try Task.checkCancellation()

        // Support either flat archive or single top-level folder archive.
        let candidateDir: URL
        if Self.isValidPackDirectory(staging) {
            candidateDir = staging
        } else if let nested = (try? fm.contentsOfDirectory(
            at: staging,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ))?.first(where: { Self.isValidPackDirectory($0) }) {
            candidateDir = nested
        } else {
            throw NSError(
                domain: "ChimeVoice",
                code: 14,
                userInfo: [NSLocalizedDescriptionKey: "语音模型压缩包结构不完整，缺少必要权重文件。"]
            )
        }

        if fm.fileExists(atPath: packDirectory.path) {
            try fm.removeItem(at: packDirectory)
        }
        try fm.moveItem(at: candidateDir, to: packDirectory)
    }

    /// Downloads and atomically installs the compact non-autoregressive Bidirectional Edit-Tagging
    /// Pass 2 pack into `voice-models/edit_tagger/` without touching the acoustic ASR backbone.
    public func downloadEditTaggerArchive(
        from archiveURL: URL,
        expectedSha256: String?,
        expectedBytes: UInt64? = nil,
        progress: @escaping @Sendable (String, Double?) async -> Void
    ) async throws {
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)

        let tmpZip = rootDirectory.appendingPathComponent(".download-edittagger-\(UUID().uuidString).zip")
        defer { try? fm.removeItem(at: tmpZip) }

        await progress("正在下载双向润色引擎（Edit-Tagger）…", 0.0)
        let response = try await ChimeProgressDownloader.download(
            from: archiveURL,
            to: tmpZip,
            fallbackTotalBytes: expectedBytes,
            timeoutSeconds: 900
        ) { written, total in
            let writtenMB = Double(written) / 1_000_000.0
            let msg: String
            let frac: Double?
            if total > 0 {
                let totalMB = Double(total) / 1_000_000.0
                let f = min(1.0, max(0.0, Double(written) / Double(total)))
                let pct = Int((f * 100.0).rounded())
                msg = String(format: "正在下载双向润色引擎：%.1f / %.1f MB (%d%%)", writtenMB, totalMB, pct)
                frac = f
            } else {
                msg = String(format: "正在下载双向润色引擎：%.1f MB…", writtenMB)
                frac = nil
            }
            Task { await progress(msg, frac) }
        }
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            throw NSError(
                domain: "ChimeVoice",
                code: 21,
                userInfo: [NSLocalizedDescriptionKey: "双向润色引擎下载失败（HTTP \(status)）。"]
            )
        }
        try Task.checkCancellation()

        if let expected = expectedSha256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !expected.isEmpty
        {
            await progress("正在校验双向润色引擎 SHA-256…", nil)
            let actual = try Self.sha256Hex(of: tmpZip)
            guard actual == expected else {
                throw NSError(
                    domain: "ChimeVoice",
                    code: 22,
                    userInfo: [NSLocalizedDescriptionKey: "安全拦截：双向润色引擎 SHA-256 校验失败。"]
                )
            }
        }
        try Task.checkCancellation()

        let staging = rootDirectory.appendingPathComponent(".partial-edittagger-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        await progress("正在解压双向润色引擎…", nil)
        let ditto = Process()
        ditto.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        ditto.arguments = ["-x", "-k", tmpZip.path, staging.path]
        try ditto.run()
        ditto.waitUntilExit()
        guard ditto.terminationStatus == 0 else {
            throw NSError(
                domain: "ChimeVoice",
                code: 23,
                userInfo: [NSLocalizedDescriptionKey: "解压双向润色引擎失败。"]
            )
        }

        let candidateDir: URL
        if Self.isValidEditTaggerDirectory(staging) {
            candidateDir = staging
        } else if let nested = (try? fm.contentsOfDirectory(
            at: staging,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ))?.first(where: { Self.isValidEditTaggerDirectory($0) }) {
            candidateDir = nested
        } else {
            throw NSError(
                domain: "ChimeVoice",
                code: 24,
                userInfo: [NSLocalizedDescriptionKey: "双向润色引擎压缩包缺少必要文件。"]
            )
        }

        if fm.fileExists(atPath: editTaggerDirectory.path) {
            try fm.removeItem(at: editTaggerDirectory)
        }
        try fm.moveItem(at: candidateDir, to: editTaggerDirectory)
    }

    static func sha256Hex(of fileURL: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 1024 * 1024), !chunk.isEmpty {
            try Task.checkCancellation()
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/// `@MainActor` observable state backing the Voice Settings tab for on-demand download & cleanup.
@MainActor
public final class VoiceModelManager: ObservableObject {
    public static let shared = VoiceModelManager()

    public let pack: VoiceModelPack
    @Published public private(set) var installed: Bool
    @Published public private(set) var installedVersion: String?
    @Published public private(set) var installedTier: VoiceModelTier
    @Published public private(set) var editTaggerInstalled: Bool
    @Published public private(set) var editTaggerVersion: String?
    @Published public private(set) var personalAdapterInstalled: Bool
    @Published public private(set) var personalAdapterEnabled: Bool
    @Published public private(set) var personalAdapterBytes: UInt64
    @Published public private(set) var activeExternalAdapterCount: Int
    @Published public private(set) var localVoiceSampleCount: Int
    @Published public private(set) var diskUsageBytes: UInt64
    @Published public private(set) var progressMessage: String?
    @Published public private(set) var downloadFraction: Double?
    @Published public private(set) var errorMessage: String?

    private var downloadTask: Task<Void, Never>?

    private init() {
        let support = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Chime/voice-models", isDirectory: true)
            ?? URL(fileURLWithPath: NSHomeDirectory())
                .appendingPathComponent("Library/Application Support/Chime/voice-models", isDirectory: true)
        let pack = VoiceModelPack(rootDirectory: support)
        self.pack = pack
        self.installed = pack.isInstalled
        self.installedVersion = pack.installedVersion
        self.installedTier = pack.installedTier
        self.editTaggerInstalled = pack.isEditTaggerInstalled
        self.editTaggerVersion = pack.editTaggerInstalledVersion
        let pa = pack.personalAdapterState
        self.personalAdapterInstalled = pa.installed
        self.personalAdapterEnabled = pa.enabled
        self.personalAdapterBytes = pa.bytes
        self.activeExternalAdapterCount = pack.activeExternalAdapterCount
        self.localVoiceSampleCount = Self.countLocalVoiceDebugSamples()
        self.diskUsageBytes = pack.totalDiskUsageBytes
        if pack.isInstalled && pack.installedTier == .pro {
            Task { @MainActor [weak self] in
                await self?.syncProAcousticLoraIfNeeded()
            }
        }
    }

    public var formattedDiskUsage: String {
        VoiceModelPack.formatByteCount(diskUsageBytes)
    }

    public func availableUpdateVersion(manifest: ChimeReleaseManifest?) -> String? {
        guard installed, let remoteVer = manifest?.voice_model_version, !remoteVer.isEmpty else {
            return nil
        }
        let localVer = installedVersion ?? "0.19.0"
        return ChimeUpdateManager.isVersionNewer(remoteVer, than: localVer) ? remoteVer : nil
    }

    public func availableEditTaggerUpdate(manifest: ChimeReleaseManifest?) -> String? {
        guard installed,
              let remoteVer = manifest?.voice_edit_tagger_version,
              !remoteVer.isEmpty,
              let urlStr = manifest?.voice_edit_tagger_url,
              !urlStr.isEmpty
        else {
            return nil
        }
        if !editTaggerInstalled {
            return remoteVer
        }
        let localVer = editTaggerVersion ?? "0.24.0"
        return ChimeUpdateManager.isVersionNewer(remoteVer, than: localVer) ? remoteVer : nil
    }

    public func refresh() {
        installed = pack.isInstalled
        installedVersion = pack.installedVersion
        installedTier = pack.installedTier
        editTaggerInstalled = pack.isEditTaggerInstalled
        editTaggerVersion = pack.editTaggerInstalledVersion
        let pa = pack.personalAdapterState
        personalAdapterInstalled = pa.installed
        personalAdapterEnabled = pa.enabled
        personalAdapterBytes = pa.bytes
        activeExternalAdapterCount = pack.activeExternalAdapterCount
        localVoiceSampleCount = Self.countLocalVoiceDebugSamples()
        diskUsageBytes = pack.totalDiskUsageBytes
    }

    private static func countLocalVoiceDebugSamples() -> Int {
        let dir = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Chime/voice-debug", isDirectory: true)
        guard let dir,
              let entries = try? FileManager.default.contentsOfDirectory(atPath: dir.path)
        else {
            return 0
        }
        return entries.filter { $0.hasSuffix(".wav") }.count
    }

    public func importExternalAdapter() {
        errorMessage = nil
        let panel = NSOpenPanel()
        panel.title = "导入个人 / 方言声学 LoRA 适配卡 (.safetensors)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let srcURL = panel.url {
            guard srcURL.pathExtension.lowercased() == "safetensors" else {
                errorMessage = "请选择 .safetensors 格式的语音 LoRA 适配卡文件"
                return
            }
            let dir = pack.adaptersDirectory
            do {
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                let dst = dir.appendingPathComponent(srcURL.lastPathComponent)
                if FileManager.default.fileExists(atPath: dst.path) {
                    try FileManager.default.removeItem(at: dst)
                }
                try FileManager.default.copyItem(at: srcURL, to: dst)
                refresh()
            } catch {
                errorMessage = "导入语音 LoRA 失败：\(error.localizedDescription)"
            }
        }
    }

    public func togglePersonalAdapter() {
        errorMessage = nil
        do {
            try pack.togglePersonalAdapter()
            refresh()
        } catch {
            errorMessage = "切换个人声学 LoRA 失败：\(error.localizedDescription)"
        }
    }

    public func removePersonalAdapter() {
        errorMessage = nil
        do {
            try pack.removePersonalAdapter()
            refresh()
        } catch {
            errorMessage = "移除个人声学 LoRA 失败：\(error.localizedDescription)"
        }
    }

    public func openAdaptersFolder() {
        let dir = pack.adaptersDirectory
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(dir)
    }

    public func downloadOfficialEditTagger() {
        guard downloadTask == nil else { return }
        errorMessage = nil
        downloadFraction = nil
        progressMessage = "正在获取双向润色引擎清单…"

        let targetPack = pack
        downloadTask = Task {
            if ChimeUpdateManager.shared.latestManifest == nil {
                await ChimeUpdateManager.shared.refreshManifest(userInitiated: false)
            }
            let manifest = ChimeUpdateManager.shared.latestManifest
            guard let urlStr = manifest?.voice_edit_tagger_url, let url = URL(string: urlStr) else {
                self.progressMessage = nil
                self.downloadFraction = nil
                self.errorMessage = "当前发版清单尚未包含双向润色引擎下载地址。"
                self.downloadTask = nil
                return
            }
            let targetVer = manifest?.voice_edit_tagger_version ?? "0.25.0"
            do {
                ChimeVoiceController.shared.shutdownWorker()
                try await targetPack.downloadEditTaggerArchive(
                    from: url,
                    expectedSha256: manifest?.voice_edit_tagger_sha256,
                    expectedBytes: manifest?.voice_edit_tagger_bytes
                ) { msg, frac in
                    await MainActor.run {
                        self.progressMessage = msg
                        self.downloadFraction = frac
                    }
                }
                targetPack.writeEditTaggerVersion(targetVer)
            } catch {
                if !Task.isCancelled {
                    self.errorMessage = error.localizedDescription
                }
            }
            self.refresh()
            self.progressMessage = nil
            self.downloadFraction = nil
            self.downloadTask = nil
        }
    }

    public func downloadOfficialPack(tier: VoiceModelTier = .standard) {
        guard downloadTask == nil else { return }
        errorMessage = nil
        downloadFraction = nil
        progressMessage = "正在获取官方语音模型清单（\(tier.shortName)）…"

        let targetPack = pack
        downloadTask = Task {
            if ChimeUpdateManager.shared.latestManifest == nil {
                await ChimeUpdateManager.shared.refreshManifest(userInitiated: false)
            }
            let manifest = ChimeUpdateManager.shared.latestManifest
            let urlString: String
            let expectedSha: String?
            let expectedBytes: UInt64?
            switch tier {
            case .standard:
                urlString = manifest?.voice_pack_url
                    ?? "https://github.com/tyrchen/chime/releases/latest/download/\(tier.defaultArchiveName)"
                expectedSha = manifest?.voice_pack_sha256
                expectedBytes = manifest?.voice_pack_bytes
            case .pro:
                urlString = manifest?.voice_pro_pack_url
                    ?? "https://github.com/tyrchen/chime/releases/latest/download/\(tier.defaultArchiveName)"
                expectedSha = manifest?.voice_pro_pack_sha256
                expectedBytes = manifest?.voice_pro_pack_bytes
            }
            let targetVersion = manifest?.effectiveVoiceModelVersion ?? "0.22.0"

            guard let url = URL(string: urlString) else {
                self.progressMessage = nil
                self.downloadFraction = nil
                self.errorMessage = "无效的语音模型下载地址。"
                self.downloadTask = nil
                return
            }

            do {
                ChimeVoiceController.shared.shutdownWorker()
                try await targetPack.downloadArchive(
                    from: url,
                    expectedSha256: expectedSha,
                    expectedBytes: expectedBytes
                ) { msg, frac in
                    await MainActor.run {
                        self.progressMessage = msg
                        self.downloadFraction = frac
                    }
                }
                targetPack.writeInstalledVersion(targetVersion, tier: tier)
                if let taggerURLStr = manifest?.voice_edit_tagger_url,
                   let taggerURL = URL(string: taggerURLStr),
                   !targetPack.isEditTaggerInstalled
                {
                    try await targetPack.downloadEditTaggerArchive(
                        from: taggerURL,
                        expectedSha256: manifest?.voice_edit_tagger_sha256,
                        expectedBytes: manifest?.voice_edit_tagger_bytes
                    ) { msg, frac in
                        await MainActor.run {
                            self.progressMessage = msg
                            self.downloadFraction = frac
                        }
                    }
                    targetPack.writeEditTaggerVersion(manifest?.voice_edit_tagger_version ?? "0.25.0")
                }
                if tier == .pro {
                    await self.syncProAcousticLoraIfNeeded(force: true)
                }
            } catch {
                if !Task.isCancelled {
                    self.errorMessage = error.localizedDescription
                }
            }
            self.refresh()
            self.progressMessage = nil
            self.downloadFraction = nil
            self.downloadTask = nil
        }
    }

    /// Automatically fetches and SHA-256-verifies the matching lightweight acoustic LoRA overlay
    /// into an installed `Pro 1.7B` voice pack without re-downloading the base weights:
    /// - 4-bit full-vocab `a8e4d4`: `adapters/acoustic_enc_a8e4d4_r24.{safetensors,json}` (~4.4 MB)
    /// - legacy 3-bit 51K `Pro S2.2`: `adapters/acoustic_enc_r24.{safetensors,json}` (~2.8 MB)
    public func syncProAcousticLoraIfNeeded(force: Bool = false) async {
        guard pack.isInstalled, pack.installedTier == .pro else { return }
        let decBits = pack.installedDecoderBits ?? 3
        guard decBits == 3 || decBits == 4 else { return }

        if ChimeUpdateManager.shared.latestManifest == nil {
            await ChimeUpdateManager.shared.refreshManifest(userInitiated: false)
        }
        guard let manifest = ChimeUpdateManager.shared.latestManifest else { return }

        let (versionOpt, urlStrOpt, shaOpt, bytesOpt, baseName): (String?, String?, String?, UInt64?, String) =
            decBits == 4
            ? (
                manifest.voice_pro_a8e4d4_lora_version,
                manifest.voice_pro_a8e4d4_lora_url,
                manifest.voice_pro_a8e4d4_lora_sha256,
                manifest.voice_pro_a8e4d4_lora_bytes,
                "acoustic_enc_a8e4d4_r24"
            )
            : (
                manifest.voice_pro_lora_version,
                manifest.voice_pro_lora_url,
                manifest.voice_pro_lora_sha256,
                manifest.voice_pro_lora_bytes,
                "acoustic_enc_r24"
            )

        guard let version = versionOpt, !version.isEmpty,
              let urlStr = urlStrOpt, let url = URL(string: urlStr),
              let expectedSha = shaOpt?
                  .trimmingCharacters(in: .whitespacesAndNewlines)
                  .lowercased(),
              !expectedSha.isEmpty
        else {
            return
        }

        let adaptersDir = pack.adaptersDirectory
        let weightsURL = adaptersDir.appendingPathComponent("\(baseName).safetensors")
        let markerURL = adaptersDir.appendingPathComponent(".\(baseName)_version")
        let installedVersion = (try? String(contentsOf: markerURL, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !force,
           FileManager.default.fileExists(atPath: weightsURL.path),
           installedVersion == version
        {
            return
        }

        let rootDir = pack.rootDirectory
        let expectedBytes = bytesOpt ?? 4_600_000
        let installed: Bool = await Task.detached(priority: .utility) {
            let fm = FileManager.default
            let tmpZip = rootDir.appendingPathComponent(".voice-lora-\(UUID().uuidString).zip")
            let staging = rootDir.appendingPathComponent(".voice-lora-extract-\(UUID().uuidString)", isDirectory: true)
            defer {
                try? fm.removeItem(at: tmpZip)
                try? fm.removeItem(at: staging)
            }
            do {
                try fm.createDirectory(at: rootDir, withIntermediateDirectories: true)
                let dlResp = try await ChimeProgressDownloader.download(
                    from: url,
                    to: tmpZip,
                    fallbackTotalBytes: expectedBytes,
                    timeoutSeconds: 180
                ) { _, _ in }
                guard let dlHttp = dlResp as? HTTPURLResponse, (200..<300).contains(dlHttp.statusCode) else {
                    return false
                }
                let actualSha = try VoiceModelPack.sha256Hex(of: tmpZip)
                guard actualSha == expectedSha else { return false }

                try fm.createDirectory(at: staging, withIntermediateDirectories: true)
                let ditto = Process()
                ditto.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
                ditto.arguments = ["-x", "-k", tmpZip.path, staging.path]
                try ditto.run()
                ditto.waitUntilExit()
                guard ditto.terminationStatus == 0 else { return false }

                let names = ["\(baseName).safetensors", "\(baseName).json"]
                guard names.allSatisfy({ fm.fileExists(atPath: staging.appendingPathComponent($0).path) }) else {
                    return false
                }
                try fm.createDirectory(at: adaptersDir, withIntermediateDirectories: true)
                for name in names {
                    let src = staging.appendingPathComponent(name)
                    let dst = adaptersDir.appendingPathComponent(name)
                    let tmpDst = adaptersDir.appendingPathComponent(".\(name).tmp-\(UUID().uuidString)")
                    try fm.copyItem(at: src, to: tmpDst)
                    _ = try fm.replaceItemAt(dst, withItemAt: tmpDst)
                }
                try Data(version.utf8).write(to: markerURL, options: .atomic)
                return true
            } catch {
                return false
            }
        }.value

        if installed {
            if !ChimeVoiceController.shared.isActive {
                ChimeVoiceController.shared.shutdownWorker()
            }
            refresh()
        }
    }

    public func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        progressMessage = nil
        downloadFraction = nil
        refresh()
    }

    public func importFromLocalDirectory(_ url: URL) {
        guard downloadTask == nil else { return }
        errorMessage = nil
        do {
            try pack.installFromLocalDirectory(url)
        } catch {
            errorMessage = error.localizedDescription
        }
        refresh()
    }

    /// Stops any warm voice worker immediately and deletes 100% of downloaded voice files.
    public func removeAllModels() {
        cancelDownload()
        ChimeVoiceController.shared.shutdownWorker()
        errorMessage = nil
        do {
            try pack.removeAll()
        } catch {
            errorMessage = error.localizedDescription
        }
        refresh()
    }
}
