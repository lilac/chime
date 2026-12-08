import BackgroundTasks
import Compression
import Foundation
import Observation

/// Opt-in iCloud Drive private dictionary sync manager (`Mac ↔ iPhone`, `DES-370`).
///
/// Architectural & privacy invariants:
/// - **Strictly opt-in (`isEnabled` defaults to `false`)**: performs zero iCloud I/O unless the
///   user explicitly enables the toggle in Settings.
/// - **Host app only (`Chime.app`)**: never runs inside `ChimeKeyboard.appex` (zero Jetsam or
///   sandbox impact on the keyboard extension).
/// - **Per-device append/replace isolation**: each device writes ONLY its own
///   `Documents/devices/<device_uuid>.chimesync.gz` file atomically via `NSFileCoordinator` and
///   reads/merges peer `devices/*.chimesync` / `*.chimesync.gz` snapshots idempotently through
///   `ChimeEngineBridge.importUserSyncData(_:)`, eliminating iCloud conflict copies.
/// - **Live keyboard notification**: posts `ChimeDarwinNotifier.post(ChimeAppGroup.habitsSyncedNotificationName)`
///   whenever peer items merge so `ChimeKeyboard.appex` reloads SQLite immediately.
@MainActor
@Observable
final class CloudSyncManager {
    static let shared = CloudSyncManager()

    static let containerIdentifier = "iCloud.app.tyrchen.chime"
    static let enabledDefaultsKey = "icloudSyncEnabled"
    static let deviceUUIDDefaultsKey = "icloudSyncDeviceUUID"
    static let lastSyncDateDefaultsKey = "icloudSyncLastSyncDate"
    static let backgroundRefreshTaskIdentifier = "app.tyrchen.chime.icloudSync"

    private static let minForegroundAutoSyncInterval: TimeInterval = 30

    var isEnabled: Bool {
        didSet {
            guard oldValue != isEnabled else { return }
            let defaults = ChimeAppGroup.sharedDefaults
            defaults.set(isEnabled, forKey: Self.enabledDefaultsKey)
            defaults.synchronize()
            if isEnabled {
                lastStatusIsError = false
                lastStatusMessage = "已开启 iCloud 私有词库同步"
                syncNow()
                scheduleBackgroundRefresh()
            } else {
                lastStatusIsError = false
                lastStatusMessage = "已关闭 iCloud 同步"
            }
        }
    }

    private(set) var isSyncing: Bool = false
    private(set) var lastSyncDate: Date?
    private(set) var lastStatusMessage: String = ""
    private(set) var lastStatusIsError: Bool = false
    private(set) var syncCompletedGeneration: Int = 0

    private var activeSyncTask: Task<Void, Never>?
    private var habitsDirtyObserver: ChimeDarwinNotifier?
    private var hasPendingLocalChanges: Bool = false

    private init() {
        let defaults = ChimeAppGroup.sharedDefaults
        self.isEnabled = defaults.bool(forKey: Self.enabledDefaultsKey)
        let savedTs = defaults.double(forKey: Self.lastSyncDateDefaultsKey)
        self.lastSyncDate = savedTs > 0 ? Date(timeIntervalSince1970: savedTs) : nil
        self.habitsDirtyObserver = ChimeDarwinNotifier(name: ChimeAppGroup.habitsDirtyNotificationName) { [weak self] in
            Task { @MainActor [weak self] in
                self?.hasPendingLocalChanges = true
            }
        }
    }

    /// Triggers an opt-in sync when the host app returns to foreground (throttled to avoid
    /// redundant bursts within 30 seconds unless the keyboard recorded fresh local habits).
    func syncIfEnabled() {
        guard isEnabled else { return }
        if !hasPendingLocalChanges,
           let last = lastSyncDate,
           Date().timeIntervalSince(last) < Self.minForegroundAutoSyncInterval
        {
            return
        }
        hasPendingLocalChanges = false
        syncNow()
    }

    /// Runs an immediate bidirectional iCloud Drive sync (read peers -> merge locally -> write
    /// this device's compressed `.chimesync.gz` snapshot).
    func syncNow() {
        guard !isSyncing else { return }
        isSyncing = true
        lastStatusIsError = false
        lastStatusMessage = "正在与 iCloud 同步…"

        let deviceID = Self.resolvedDeviceUUID()
        let containerID = Self.containerIdentifier

        activeSyncTask = Task { [weak self] in
            guard let self else { return }
            await self.performSyncCycle(deviceID: deviceID, containerID: containerID)
        }
    }

    /// Schedules a periodic iOS background app refresh for opt-in iCloud dictionary sync.
    func scheduleBackgroundRefresh() {
        guard isEnabled else { return }
        let request = BGAppRefreshTaskRequest(identifier: Self.backgroundRefreshTaskIdentifier)
        request.earliestBeginDate = Date(timeIntervalSinceNow: 30 * 60)
        try? BGTaskScheduler.shared.submit(request)
    }

    // MARK: - Sync Cycle

    private struct PeerReadBatch: Sendable {
        let devicesDirURL: URL?
        let peerPayloads: [Data]
        let peerFileCount: Int
        let pendingDownloadCount: Int
        let errorMessage: String?
    }

    private func performSyncCycle(deviceID: String, containerID: String) async {
        defer {
            isSyncing = false
            activeSyncTask = nil
        }

        // Phase 1 (off main thread): resolve iCloud ubiquity container and read peer device files.
        let readBatch = await Task.detached(priority: .utility) {
            Self.readPeerSnapshots(deviceID: deviceID, containerID: containerID)
        }.value

        if let errorMessage = readBatch.errorMessage {
            lastStatusIsError = true
            lastStatusMessage = errorMessage
            return
        }
        guard let devicesDirURL = readBatch.devicesDirURL else {
            lastStatusIsError = true
            lastStatusMessage = "未检测到 iCloud Drive 容器，请在系统设置中开启 iCloud 云盘。"
            return
        }

        // Phase 2 (@MainActor): idempotently merge all peer snapshots into the local SQLite store.
        let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.icloud")
        var mergedHabits = 0
        var mergedBigrams = 0
        var mergedOther = 0
        var mergedAnyPeer = false

        for payload in readBatch.peerPayloads {
            if let report = bridge.importUserSyncData(payload) {
                mergedHabits += report.habitsMerged
                mergedBigrams += report.bigramsMerged
                mergedOther += report.appAffinityMerged + report.negativeFeedbackMerged
                if report.habitsMerged > 0
                    || report.bigramsMerged > 0
                    || report.appAffinityMerged > 0
                    || report.negativeFeedbackMerged > 0
                {
                    mergedAnyPeer = true
                }
            }
        }

        if mergedAnyPeer {
            ChimeDarwinNotifier.post(ChimeAppGroup.habitsSyncedNotificationName)
        }
        bridge.refreshSharedVoiceHotwords()

        // Phase 3 (@MainActor export -> off main thread atomic coordinated write of ONLY our file).
        guard let localJSON = bridge.exportUserSyncData() else {
            lastStatusIsError = true
            lastStatusMessage = "导出本地个人词库快照失败。"
            return
        }

        let writeError = await Task.detached(priority: .utility) {
            Self.writeOwnSnapshot(
                localJSON: localJSON,
                deviceID: deviceID,
                devicesDirURL: devicesDirURL
            )
        }.value

        if let writeError {
            lastStatusIsError = true
            lastStatusMessage = "写入 iCloud 同步文件失败：\(writeError)"
            return
        }

        let now = Date()
        lastSyncDate = now
        ChimeAppGroup.sharedDefaults.set(now.timeIntervalSince1970, forKey: Self.lastSyncDateDefaultsKey)
        syncCompletedGeneration += 1
        lastStatusIsError = false

        if mergedHabits > 0 || mergedBigrams > 0 || mergedOther > 0 {
            lastStatusMessage = "已同步：合并 \(mergedHabits) 条个人习惯、\(mergedBigrams) 条连词（共 \(readBatch.peerFileCount) 台其他设备）"
        } else if readBatch.pendingDownloadCount > 0 {
            lastStatusMessage = "已上传本机词库，正在从 iCloud 下载 \(readBatch.pendingDownloadCount) 份其他设备词库…"
        } else if readBatch.peerFileCount > 0 {
            lastStatusMessage = "已与 \(readBatch.peerFileCount) 台其他设备完成同步，词库已是最新。"
        } else {
            lastStatusMessage = "已上传本机词库至 iCloud，等待其他设备同步。"
        }
    }

    // MARK: - Coordinated iCloud File I/O (Off-Main)

    private static func resolvedDeviceUUID() -> String {
        let defaults = ChimeAppGroup.sharedDefaults
        if let existing = defaults.string(forKey: deviceUUIDDefaultsKey), !existing.isEmpty {
            return existing
        }
        let created = UUID().uuidString.lowercased()
        defaults.set(created, forKey: deviceUUIDDefaultsKey)
        return created
    }

    private nonisolated static func readPeerSnapshots(
        deviceID: String,
        containerID: String
    ) -> PeerReadBatch {
        let fm = FileManager.default
        guard let containerURL = fm.url(forUbiquityContainerIdentifier: containerID) else {
            return PeerReadBatch(
                devicesDirURL: nil,
                peerPayloads: [],
                peerFileCount: 0,
                pendingDownloadCount: 0,
                errorMessage: "未检测到 iCloud Drive 容器，请确认已登录 Apple ID 并开启 iCloud 云盘。"
            )
        }

        let devicesDir = containerURL
            .appendingPathComponent("Documents", isDirectory: true)
            .appendingPathComponent("devices", isDirectory: true)

        var dirError: NSError?
        var dirCreateFailure: String?
        let coordinator = NSFileCoordinator(filePresenter: nil)
        coordinator.coordinate(writingItemAt: devicesDir, options: .forMerging, error: &dirError) { url in
            do {
                try fm.createDirectory(at: url, withIntermediateDirectories: true)
            } catch {
                dirCreateFailure = error.localizedDescription
            }
        }
        if let err = dirError {
            return PeerReadBatch(
                devicesDirURL: nil,
                peerPayloads: [],
                peerFileCount: 0,
                pendingDownloadCount: 0,
                errorMessage: "协调访问 iCloud 目录失败：\(err.localizedDescription)"
            )
        }
        if let dirCreateFailure {
            return PeerReadBatch(
                devicesDirURL: nil,
                peerPayloads: [],
                peerFileCount: 0,
                pendingDownloadCount: 0,
                errorMessage: "创建 iCloud 同步目录失败：\(dirCreateFailure)"
            )
        }

        let entries: [URL]
        do {
            entries = try fm.contentsOfDirectory(
                at: devicesDir,
                includingPropertiesForKeys: [.ubiquitousItemDownloadingStatusKey, .isRegularFileKey],
                options: []
            )
        } catch {
            return PeerReadBatch(
                devicesDirURL: devicesDir,
                peerPayloads: [],
                peerFileCount: 0,
                pendingDownloadCount: 0,
                errorMessage: "读取 iCloud 设备列表失败：\(error.localizedDescription)"
            )
        }

        let ownBase = deviceID.lowercased()
        var payloads: [Data] = []
        var peerCount = 0
        var pendingDownloads = 0

        for url in entries {
            let fileName = url.lastPathComponent
            let lowerName = fileName.lowercased()

            // Trigger download for evicted iCloud placeholder files (`*.chimesync*.icloud`).
            if lowerName.hasPrefix(".") && lowerName.hasSuffix(".icloud") {
                if lowerName.contains(".chimesync") && !lowerName.contains(ownBase) {
                    try? fm.startDownloadingUbiquitousItem(at: url)
                    pendingDownloads += 1
                }
                continue
            }

            let isCompressedSync = lowerName.hasSuffix(".chimesync.gz")
            let isRawSync = lowerName.hasSuffix(".chimesync")
            guard isCompressedSync || isRawSync else { continue }

            // Strictly skip our own device file so we never re-import our own snapshot.
            if lowerName == "\(ownBase).chimesync.gz" || lowerName == "\(ownBase).chimesync" {
                continue
            }

            peerCount += 1
            if let values = try? url.resourceValues(forKeys: [.ubiquitousItemDownloadingStatusKey]),
               let status = values.ubiquitousItemDownloadingStatus,
               status == .notDownloaded
            {
                try? fm.startDownloadingUbiquitousItem(at: url)
                pendingDownloads += 1
                continue
            }

            var readErr: NSError?
            var rawBytes: Data?
            coordinator.coordinate(readingItemAt: url, options: [], error: &readErr) { coordinatedURL in
                rawBytes = try? Data(contentsOf: coordinatedURL)
            }
            if let rawBytes, let decodedJSON = decodeSyncPayload(rawBytes) {
                payloads.append(decodedJSON)
            }
        }

        return PeerReadBatch(
            devicesDirURL: devicesDir,
            peerPayloads: payloads,
            peerFileCount: peerCount,
            pendingDownloadCount: pendingDownloads,
            errorMessage: nil
        )
    }

    private nonisolated static func writeOwnSnapshot(
        localJSON: Data,
        deviceID: String,
        devicesDirURL: URL
    ) -> String? {
        let compressedPayload = compressZlib(localJSON)
        let targetFileName = compressedPayload != nil
            ? "\(deviceID).chimesync.gz"
            : "\(deviceID).chimesync"
        let payloadToWrite = compressedPayload ?? localJSON
        let targetURL = devicesDirURL.appendingPathComponent(targetFileName, isDirectory: false)

        var coordError: NSError?
        var writeErrorMessage: String?
        let coordinator = NSFileCoordinator(filePresenter: nil)
        coordinator.coordinate(writingItemAt: targetURL, options: .forReplacing, error: &coordError) { url in
            do {
                try payloadToWrite.write(to: url, options: .atomic)
            } catch {
                writeErrorMessage = error.localizedDescription
            }
        }
        if let coordError {
            return coordError.localizedDescription
        }
        return writeErrorMessage
    }

    // MARK: - Compression (`COMPRESSION_ZLIB` + Gzip / Raw JSON Fallback)

    private nonisolated static func compressZlib(_ data: Data) -> Data? {
        guard !data.isEmpty else { return nil }
        let dstCapacity = max(data.count + 64, 1024)
        var dstBuffer = [UInt8](repeating: 0, count: dstCapacity)
        let written: Int = data.withUnsafeBytes { srcPtr in
            guard let base = srcPtr.bindMemory(to: UInt8.self).baseAddress else { return 0 }
            return compression_encode_buffer(
                &dstBuffer,
                dstCapacity,
                base,
                data.count,
                nil,
                COMPRESSION_ZLIB
            )
        }
        guard written > 0 else {
            return try? (data as NSData).compressed(using: .zlib) as Data
        }
        return Data(dstBuffer.prefix(written))
    }

    private nonisolated static func decodeSyncPayload(_ data: Data) -> Data? {
        guard !data.isEmpty else { return nil }
        // 1. Raw uncompressed UTF-8 JSON (`.chimesync` fallback).
        if isLikelyJSONObject(data) {
            return data
        }
        // 2. Apple `COMPRESSION_ZLIB` raw deflate stream.
        if let decompressed = try? (data as NSData).decompressed(using: .zlib) as Data,
           isLikelyJSONObject(decompressed)
        {
            return decompressed
        }
        // 3. Standard RFC 1952 gzip container (`0x1f 0x8b`) wrapping a raw deflate payload.
        if let deflateSlice = stripGzipWrapper(data),
           let decompressed = try? (deflateSlice as NSData).decompressed(using: .zlib) as Data,
           isLikelyJSONObject(decompressed)
        {
            return decompressed
        }
        return nil
    }

    private nonisolated static func isLikelyJSONObject(_ data: Data) -> Bool {
        for byte in data {
            switch byte {
            case 0x20, 0x09, 0x0A, 0x0D:
                continue
            case UInt8(ascii: "{"):
                return true
            default:
                return false
            }
        }
        return false
    }

    private nonisolated static func stripGzipWrapper(_ data: Data) -> Data? {
        guard data.count > 18 else { return nil }
        let bytes = [UInt8](data)
        guard bytes[0] == 0x1F, bytes[1] == 0x8B, bytes[2] == 0x08 else { return nil }
        let flags = bytes[3]
        var offset = 10
        if (flags & 0x04) != 0 {
            guard offset + 2 <= bytes.count else { return nil }
            let xlen = Int(bytes[offset]) | (Int(bytes[offset + 1]) << 8)
            offset += 2 + xlen
        }
        if (flags & 0x08) != 0 {
            while offset < bytes.count && bytes[offset] != 0 { offset += 1 }
            offset += 1
        }
        if (flags & 0x10) != 0 {
            while offset < bytes.count && bytes[offset] != 0 { offset += 1 }
            offset += 1
        }
        if (flags & 0x02) != 0 {
            offset += 2
        }
        let end = bytes.count - 8
        guard offset < end else { return nil }
        return Data(bytes[offset..<end])
    }
}
