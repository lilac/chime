import AppKit
import CryptoKit
import Foundation

/// Signed static release manifest published at `https://tyrchen.github.io/chime/releases-manifest.json`.
public struct ChimeReleaseManifest: Codable, Sendable, Equatable {
    public let version: String
    public let pkg_sha256: String
    public let zip_sha256: String
    public let classics_sha256: String
    public let tech_sha256: String
    /// Optional lightweight App-only `.zip` (~22 MB, omits `Resources/neural` when base model is
    /// already stored in `~/Library/Application Support/Chime/neural`).
    public let app_zip_url: String?
    public let app_zip_sha256: String?
    public let app_zip_bytes: UInt64?
    /// Independent semantic version and archive metadata for the Tier-1 base neural model pack.
    public let base_model_version: String?
    public let base_model_url: String?
    public let base_model_sha256: String?
    public let base_model_bytes: UInt64?
    /// Independent semantic version for official `.imepack` cartridges (defaults to `version` on legacy manifests).
    public let packs_version: String?
    /// GitHub Release tag hosting the official `.imepack.zip` archives (defaults to `v<version>` on legacy manifests).
    public let packs_release_tag: String?
    /// Independent semantic version for the optional offline MLX voice model pack.
    public let voice_model_version: String?
    /// Optional direct HTTPS URL for the official self-quantized MLX offline voice model pack.
    public let voice_pack_url: String?
    /// Optional SHA-256 checksum for the official voice pack archive.
    public let voice_pack_sha256: String?
    /// Optional byte size for the official voice pack archive.
    public let voice_pack_bytes: UInt64?
    /// Optional direct HTTPS URL for the flagship Pro 1.7B MLX offline voice model pack (macOS).
    public let voice_pro_pack_url: String?
    /// Optional SHA-256 checksum for the flagship Pro 1.7B voice pack archive.
    public let voice_pro_pack_sha256: String?
    /// Optional byte size for the flagship Pro 1.7B voice pack archive.
    public let voice_pro_pack_bytes: UInt64?
    /// Optional independent version & archive metadata for the non-autoregressive Bidirectional
    /// Edit-Tagging Pass 2 pack (`voice-models/edit_tagger/`).
    public let voice_edit_tagger_version: String?
    public let voice_edit_tagger_url: String?
    public let voice_edit_tagger_sha256: String?
    public let voice_edit_tagger_bytes: UInt64?
    /// Optional lightweight (`~2.8 MB`) Audio-Encoder-Only Rank-24 LoRA overlay for the legacy
    /// 3-bit Pro 1.7B voice pack (`adapters/acoustic_enc_r24.{safetensors,json}`).
    public let voice_pro_lora_version: String?
    public let voice_pro_lora_url: String?
    public let voice_pro_lora_sha256: String?
    public let voice_pro_lora_bytes: UInt64?
    /// Optional lightweight (`~4.4 MB`) Dual-Locus Bilingual Acoustic & Context-Following LoRA
    /// overlay for the full-vocab 4-bit `a8e4d4` Pro 1.7B voice pack
    /// (`adapters/acoustic_enc_a8e4d4_r24.{safetensors,json}`).
    public let voice_pro_a8e4d4_lora_version: String?
    public let voice_pro_a8e4d4_lora_url: String?
    public let voice_pro_a8e4d4_lora_sha256: String?
    public let voice_pro_a8e4d4_lora_bytes: UInt64?

    public var effectivePacksVersion: String {
        if let v = packs_version, !v.isEmpty { return v }
        return version
    }

    public var effectivePacksReleaseTag: String {
        if let tag = packs_release_tag, !tag.isEmpty { return tag }
        return "v\(version)"
    }

    public var effectiveBaseModelVersion: String {
        if let v = base_model_version, !v.isEmpty { return v }
        return "0.17.1"
    }

    public var effectiveVoiceModelVersion: String {
        if let v = voice_model_version, !v.isEmpty { return v }
        return "0.19.0"
    }
}

/// Metadata for official first-party `.imepack` cartridges available for 1-click installation.
public struct OfficialPackCatalogItem: Identifiable, Sendable {
    public let id: String
    public let title: String
    public let routingBadge: String
    public let summary: String
    public let approxSize: String

    public static let catalog: [OfficialPackCatalogItem] = [
        OfficialPackCatalogItem(
            id: "classics-poetry",
            title: "古典诗词曲赋与成语全库",
            routingBadge: "古汉语语境自动激活",
            summary: "26.6 万古典词条 + 23.1 万条全篇逐句 Tab 续写链 + 12L SNLM Rank-8 古文 LoRA",
            approxSize: "~15 MB"
        ),
        OfficialPackCatalogItem(
            id: "tech-developer",
            title: "开发者中英技术双语包",
            routingBadge: "终端 / IDE 自动激活",
            summary: "Rust / Swift / AI / 云原生双语术语与精确驼峰大小写 + 12L SNLM Rank-8 技术 LoRA",
            approxSize: "~3.8 MB"
        )
    ]
}

/// Zero-telemetry, cryptographically verified (`SHA-256` + Apple `Developer ID` signature)
/// native updater and `.imepack` cartridge downloader for Chime IME.
@MainActor
public final class ChimeUpdateManager: ObservableObject {
    public static let shared = ChimeUpdateManager()

    private nonisolated static let expectedTeamId = "P5YL2MWHJ8"
    private nonisolated static let expectedBundleId = "app.tyrchen.inputmethod.Chime"
    private static let manifestURLs: [URL] = [
        URL(string: "https://tyrchen.github.io/chime/releases-manifest.json")!,
        URL(string: "https://raw.githubusercontent.com/tyrchen/chime/main/site/releases-manifest.json")!
    ]
    private static let checkIntervalSeconds: TimeInterval = 86_400
    private static let lastAutoCheckDefaultsKey = "chime.updater.lastAutoCheckEpoch"
    private static let lastPromptedVersionDefaultsKey = "chime.updater.lastPromptedVersion"

    @Published public private(set) var currentVersion: String
    @Published public private(set) var latestManifest: ChimeReleaseManifest?
    @Published public private(set) var availableAppUpdate: ChimeReleaseManifest?
    @Published public private(set) var availableBaseModelUpdate: ChimeReleaseManifest?
    @Published public private(set) var installedBaseModelVersion: String?
    @Published public private(set) var isChecking: Bool = false
    @Published public private(set) var isUpdatingApp: Bool = false
    @Published public private(set) var isUpdatingBaseModel: Bool = false
    @Published public private(set) var downloadFraction: Double?
    @Published public private(set) var activePackDownloadId: String?
    @Published public private(set) var statusMessage: String = ""

    private var periodicTimer: Timer?

    private struct LocalModelVersionMeta: Codable {
        let version: String
    }

    public nonisolated static var userNeuralDirectory: URL {
        let base = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support", isDirectory: true)
        return base.appendingPathComponent("Chime/neural", isDirectory: true)
    }

    public nonisolated static func readInstalledBaseModelVersion(at dir: URL = userNeuralDirectory) -> String? {
        let fm = FileManager.default
        guard fm.fileExists(atPath: dir.appendingPathComponent("model.safetensors").path) else {
            return nil
        }
        let metaURL = dir.appendingPathComponent("version.json")
        if let data = try? Data(contentsOf: metaURL),
           let meta = try? JSONDecoder().decode(LocalModelVersionMeta.self, from: data),
           !meta.version.isEmpty
        {
            return meta.version
        }
        return "0.17.1"
    }

    private nonisolated static func writeBaseModelVersion(_ version: String, to dir: URL) {
        if let data = try? JSONEncoder().encode(LocalModelVersionMeta(version: version)) {
            try? data.write(to: dir.appendingPathComponent("version.json"), options: .atomic)
        }
    }

    private init() {
        self.currentVersion = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "0.9.0"
        self.installedBaseModelVersion = Self.readInstalledBaseModelVersion()
    }

    /// Starts the non-intrusive 24-hour background update check scheduler (respects `auto_check_updates`).
    public func startBackgroundScheduler() {
        guard periodicTimer == nil else { return }

        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(8))
            await self?.runScheduledCheckIfDue()
        }

        periodicTimer = Timer.scheduledTimer(withTimeInterval: 21_600, repeats: true) { [weak self] _ in
            Task { @MainActor in
                await self?.runScheduledCheckIfDue()
            }
        }
    }

    /// Triggered when the user clicks "检查更新…" in the menu bar or Preferences.
    public func checkForUpdatesInteractive(openSettingsWindow: Bool = false) {
        if openSettingsWindow {
            ChimeSettingsWindowController.shared.showWindow()
        }
        Task { @MainActor in
            await refreshManifest(userInitiated: true)
        }
    }

    /// Fetches `releases-manifest.json` silently if not already cached in memory (used when opening
    /// the `.imepack` cartridge tab so version badges populate cleanly).
    public func ensureManifestLoadedQuietly() {
        guard latestManifest == nil, !isChecking else { return }
        let autoEnabled = ChimeEngineBridge.shared.getConfig()?.auto_check_updates ?? true
        guard autoEnabled else { return }
        Task { @MainActor in
            await refreshManifest(userInitiated: false)
        }
    }

    private func runScheduledCheckIfDue() async {
        let cfg = ChimeEngineBridge.shared.getConfig() ?? .default
        guard cfg.auto_check_updates else { return }

        let now = Date().timeIntervalSince1970
        let last = UserDefaults.standard.double(forKey: Self.lastAutoCheckDefaultsKey)
        guard now - last >= Self.checkIntervalSeconds else { return }

        UserDefaults.standard.set(now, forKey: Self.lastAutoCheckDefaultsKey)
        await refreshManifest(userInitiated: false)
    }

    /// Performs a zero-cookie, ephemeral read-only HTTPS GET of `releases-manifest.json`.
    public func refreshManifest(userInitiated: Bool) async {
        guard !isChecking else { return }
        isChecking = true
        if userInitiated {
            statusMessage = "正在检查最新版本…"
        }
        defer { isChecking = false }

        let session = Self.makeZeroTelemetrySession()
        var fetched: ChimeReleaseManifest?
        for url in Self.manifestURLs {
            do {
                let (data, resp) = try await session.data(from: url)
                guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                    continue
                }
                let candidate = try JSONDecoder().decode(ChimeReleaseManifest.self, from: data)
                if let prev = fetched {
                    if Self.isVersionNewer(candidate.version, than: prev.version) {
                        fetched = candidate
                    }
                } else {
                    fetched = candidate
                }
            } catch {
                continue
            }
        }

        guard let manifest = fetched else {
            if userInitiated {
                statusMessage = "无法连接更新源，请检查网络或稍后重试。"
            }
            return
        }

        latestManifest = manifest
        installedBaseModelVersion = Self.readInstalledBaseModelVersion()
        if let remoteBaseVer = manifest.base_model_version,
           let remoteBaseUrl = manifest.base_model_url,
           let remoteBaseSha = manifest.base_model_sha256,
           !remoteBaseVer.isEmpty, !remoteBaseUrl.isEmpty, !remoteBaseSha.isEmpty
        {
            let localBaseVer = installedBaseModelVersion ?? "0.17.1"
            availableBaseModelUpdate = Self.isVersionNewer(remoteBaseVer, than: localBaseVer) ? manifest : nil
        } else {
            availableBaseModelUpdate = nil
        }
        UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: Self.lastAutoCheckDefaultsKey)

        if Self.isVersionNewer(manifest.version, than: currentVersion) {
            availableAppUpdate = manifest
            statusMessage = "发现新版本 v\(manifest.version)（当前 v\(currentVersion)），可一键安全升级。"
            if !userInitiated {
                maybePromptBackgroundUpdateOnce(manifest: manifest)
            }
        } else {
            availableAppUpdate = nil
            if userInitiated {
                statusMessage = "当前已是最新版本（v\(currentVersion)）。"
            }
            // Automatically hot-update any installed official `.imepack` cartridge, base neural
            // model, or already-installed offline voice pack whose version lags the active release
            // so users never have to manually click a second model-update button after upgrading.
            await autoUpdateOutdatedOfficialPacks(manifest: manifest)
            autoUpdateOutdatedInstalledModels(manifest: manifest)
        }
    }

    private func autoUpdateOutdatedInstalledModels(manifest: ChimeReleaseManifest) {
        if availableBaseModelUpdate != nil, !isUpdatingBaseModel {
            installOrUpdateBaseModel()
        }
        let voiceMgr = VoiceModelManager.shared
        voiceMgr.refresh()
        if let remoteVoiceVer = voiceMgr.availableUpdateVersion(manifest: manifest),
           voiceMgr.progressMessage == nil
        {
            statusMessage = "正在后台自动升级离线语音模型至 v\(remoteVoiceVer)…"
            voiceMgr.downloadOfficialPack()
        }
    }

    private func autoUpdateOutdatedOfficialPacks(manifest: ChimeReleaseManifest) async {
        guard activePackDownloadId == nil else { return }
        guard let installed = ChimeEngineBridge.shared.getStatus()?.pack_details else { return }
        let officialIds: Set<String> = ["classics-poetry", "tech-developer"]
        let targetPacksVersion = manifest.effectivePacksVersion
        for pack in installed where officialIds.contains(pack.id) {
            if Self.isVersionNewer(targetPacksVersion, than: pack.version) {
                await downloadAndInstallOfficialPack(packId: pack.id, manifest: manifest)
            }
        }
    }

    private func maybePromptBackgroundUpdateOnce(manifest: ChimeReleaseManifest) {
        let lastPrompted = UserDefaults.standard.string(forKey: Self.lastPromptedVersionDefaultsKey)
        guard lastPrompted != manifest.version else { return }
        // Never interrupt active Pinyin composition!
        guard !CandidatePanel.shared.isVisible else { return }

        UserDefaults.standard.set(manifest.version, forKey: Self.lastPromptedVersionDefaultsKey)
        let alert = NSAlert()
        alert.messageText = "发现 Chime 拼音新版本 v\(manifest.version)"
        alert.informativeText = "当前版本为 v\(currentVersion)。新版本已通过 Apple 官方公证与 SHA-256 完整性签名校验，是否前往偏好设置一键升级？"
        alert.alertStyle = .informational
        alert.addButton(withTitle: "立即升级")
        alert.addButton(withTitle: "稍后提醒")
        NSApp.activate(ignoringOtherApps: true)
        if alert.runModal() == .alertFirstButtonReturn {
            ChimeSettingsWindowController.shared.showWindow()
            installAvailableAppUpdate()
        }
    }

    /// Downloads, verifies (`SHA-256` + Apple Developer ID `P5YL2MWHJ8`), and installs the latest
    /// Chime release via either user-space `.zip` hot-swap (`~/Library/Input Methods`) or
    /// notarized `.pkg` upgrade (`/Library/Input Methods`).
    public func installAvailableAppUpdate() {
        guard let manifest = availableAppUpdate, !isUpdatingApp else { return }
        isUpdatingApp = true

        Task { @MainActor in
            defer { isUpdatingApp = false }
            let bundleURL = Bundle.main.bundleURL
            let parentDir = bundleURL.deletingLastPathComponent().path
            let isUserWritableInstall = FileManager.default.isWritableFile(atPath: parentDir)

            if isUserWritableInstall {
                await performUserSpaceZipUpdate(manifest: manifest, targetBundleURL: bundleURL)
            } else {
                await performSystemPkgUpdate(manifest: manifest)
            }
        }
    }

    /// Migrates bundled `Chime.app/Contents/Resources/neural` into `~/Library/Application Support/Chime/neural`
    /// once (zero download) so subsequent App upgrades can use the lightweight ~22 MB `Chime-app` channel.
    @discardableResult
    private func migrateBundledNeuralIfNeeded(targetBundleURL: URL, manifest: ChimeReleaseManifest) -> Bool {
        let fm = FileManager.default
        let dstDir = Self.userNeuralDirectory
        if fm.fileExists(atPath: dstDir.appendingPathComponent("model.safetensors").path) {
            return true
        }
        let bundledNeural = targetBundleURL.appendingPathComponent("Contents/Resources/neural", isDirectory: true)
        guard fm.fileExists(atPath: bundledNeural.appendingPathComponent("model.safetensors").path) else {
            return false
        }
        do {
            let parent = dstDir.deletingLastPathComponent()
            try fm.createDirectory(at: parent, withIntermediateDirectories: true)
            let staging = parent.appendingPathComponent(".neural-migrate-\(UUID().uuidString)", isDirectory: true)
            try? fm.removeItem(at: staging)
            try fm.copyItem(at: bundledNeural, to: staging)
            if fm.fileExists(atPath: dstDir.path) {
                try fm.removeItem(at: dstDir)
            }
            try fm.moveItem(at: staging, to: dstDir)
            if !fm.fileExists(atPath: dstDir.appendingPathComponent("version.json").path) {
                Self.writeBaseModelVersion(manifest.effectiveBaseModelVersion, to: dstDir)
            }
            installedBaseModelVersion = Self.readInstalledBaseModelVersion(at: dstDir)
            return true
        } catch {
            return false
        }
    }

    private func performUserSpaceZipUpdate(manifest: ChimeReleaseManifest, targetBundleURL: URL) async {
        let ver = manifest.version
        let hasDecoupledNeural = migrateBundledNeuralIfNeeded(targetBundleURL: targetBundleURL, manifest: manifest)
        let useLiteAppZip = hasDecoupledNeural
            && (manifest.app_zip_url?.isEmpty == false)
            && (manifest.app_zip_sha256?.isEmpty == false)

        let downloadURLString: String
        let expectedZipSha: String
        let expectedZipBytes: UInt64?
        let labelPrefix: String
        if useLiteAppZip, let liteURL = manifest.app_zip_url, let liteSha = manifest.app_zip_sha256 {
            downloadURLString = liteURL
            expectedZipSha = liteSha.lowercased()
            expectedZipBytes = manifest.app_zip_bytes ?? 17_000_000
            labelPrefix = "正在下载 Chime v\(ver) 轻量更新包"
        } else {
            downloadURLString = "https://github.com/tyrchen/chime/releases/download/v\(ver)/Chime-v\(ver)-macos-arm64.zip"
            expectedZipSha = manifest.zip_sha256.lowercased()
            expectedZipBytes = nil
            labelPrefix = "正在下载 Chime v\(ver) 应用包"
        }

        guard let url = URL(string: downloadURLString) else {
            statusMessage = "无效的下载地址。"
            return
        }
        downloadFraction = 0.0
        statusMessage = "\(labelPrefix)…"
        defer { downloadFraction = nil }
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-update-\(UUID().uuidString)", isDirectory: true)

        do {
            try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
            let zipPath = workDir.appendingPathComponent("Chime-v\(ver).zip")
            let resp = try await downloadWithLiveProgress(
                from: url,
                to: zipPath,
                labelPrefix: labelPrefix,
                fallbackTotalBytes: expectedZipBytes,
                timeoutSeconds: 300
            )
            guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "下载失败（HTTP 状态异常）。"
                return
            }

            downloadFraction = nil
            statusMessage = "下载完成，正在校验 SHA-256 与 Apple Developer ID 签名…"
            let actualHash = try Self.sha256Hex(of: zipPath)
            guard actualHash == expectedZipSha else {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "安全拦截：SHA-256 校验不匹配，已中止更新。"
                return
            }

            let unpackDir = workDir.appendingPathComponent("unpacked", isDirectory: true)
            try FileManager.default.createDirectory(at: unpackDir, withIntermediateDirectories: true)
            guard Self.runProcess("/usr/bin/ditto", ["-x", "-k", zipPath.path, unpackDir.path]).exitCode == 0 else {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "解压应用包失败。"
                return
            }

            let newAppURL = unpackDir.appendingPathComponent("Chime.app", isDirectory: true)
            guard Self.verifyAppCodeSignature(appURL: newAppURL) else {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "安全拦截：Apple Developer ID 代码签名校验未通过。"
                return
            }

            statusMessage = "校验通过，正在无缝热替换并重启输入法…"
            let backupURL = targetBundleURL.deletingLastPathComponent()
                .appendingPathComponent("Chime.app.old-\(ProcessInfo.processInfo.processIdentifier)")
            try? FileManager.default.removeItem(at: backupURL)
            if FileManager.default.fileExists(atPath: targetBundleURL.path) {
                try FileManager.default.moveItem(at: targetBundleURL, to: backupURL)
            }
            do {
                try FileManager.default.moveItem(at: newAppURL, to: targetBundleURL)
            } catch {
                // Roll back atomically if moving into target failed
                try? FileManager.default.moveItem(at: backupURL, to: targetBundleURL)
                throw error
            }
            try? FileManager.default.removeItem(at: backupURL)
            try? FileManager.default.removeItem(at: workDir)

            _ = Self.runProcess("/usr/bin/xattr", ["-dr", "com.apple.quarantine", targetBundleURL.path])
            _ = Self.runProcess("/usr/bin/touch", [targetBundleURL.deletingLastPathComponent().path])

            let lsregister = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
            _ = Self.runProcess(lsregister, ["-f", "-R", "-trusted", targetBundleURL.path])

            let newBinPath = targetBundleURL.appendingPathComponent("Contents/MacOS/Chime").path
            if FileManager.default.isExecutableFile(atPath: newBinPath) {
                _ = Self.runProcess(newBinPath, ["--reregister", targetBundleURL.path])
            }

            // Restart ONLY Chime.app while keeping `imklaunchagent` alive so the living broker
            // immediately broadcasts Chime's new XPC endpoint to all already-open client apps
            // (killing `imklaunchagent` severs existing windows' IMK sessions until app restart).
            // If an older install ever boots into a blank/unhealthy TIS state, the new binary's
            // `performOneShotUpgradeSelfHealIfNeeded()` will heal it automatically on launch.
            let relaunch = Process()
            relaunch.executableURL = URL(fileURLWithPath: "/bin/sh")
            let escaped = targetBundleURL.path.replacingOccurrences(of: "'", with: "'\\''")
            relaunch.arguments = [
                "-c",
                "sleep 0.35; /usr/bin/open -g -a '\(escaped)' 2>/dev/null || true"
            ]
            try? relaunch.run()
            exit(0)
        } catch {
            try? FileManager.default.removeItem(at: workDir)
            statusMessage = "更新失败：\(error.localizedDescription)"
        }
    }

    private func downloadWithLiveProgress(
        from url: URL,
        to destinationURL: URL,
        labelPrefix: String,
        fallbackTotalBytes: UInt64?,
        timeoutSeconds: TimeInterval
    ) async throws -> URLResponse {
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
        defer { gate.close() }
        return try await ChimeProgressDownloader.download(
            from: url,
            to: destinationURL,
            fallbackTotalBytes: fallbackTotalBytes,
            timeoutSeconds: timeoutSeconds
        ) { [weak self] written, total in
            let wMB = Double(written) / 1_000_000.0
            let msg: String
            let frac: Double?
            if total > 0 {
                let tMB = Double(total) / 1_000_000.0
                let f = min(1.0, max(0.0, Double(written) / Double(total)))
                msg = String(format: "%@：%.1f / %.1f MB (%d%%)", labelPrefix, wMB, tMB, Int((f * 100).rounded()))
                frac = f
            } else {
                msg = String(format: "%@：%.1f MB…", labelPrefix, wMB)
                frac = nil
            }
            Task { @MainActor [weak self] in
                guard gate.isOpen else { return }
                self?.statusMessage = msg
                self?.downloadFraction = frac
            }
        }
    }

    private func performSystemPkgUpdate(manifest: ChimeReleaseManifest) async {
        let ver = manifest.version
        guard let url = URL(string: "https://github.com/tyrchen/chime/releases/download/v\(ver)/Chime-v\(ver)-macos-arm64.pkg") else {
            statusMessage = "无效的安装包地址。"
            return
        }
        let labelPrefix = "正在下载 Chime v\(ver) 系统安装包 (.pkg)"
        downloadFraction = 0.0
        statusMessage = "\(labelPrefix)…"
        defer { downloadFraction = nil }
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-pkg-\(UUID().uuidString)", isDirectory: true)

        do {
            try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
            let pkgURL = workDir.appendingPathComponent("Chime-v\(ver)-macos-arm64.pkg")
            let resp = try await downloadWithLiveProgress(
                from: url,
                to: pkgURL,
                labelPrefix: labelPrefix,
                fallbackTotalBytes: nil,
                timeoutSeconds: 600
            )
            guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "下载安装包失败（HTTP 状态异常）。"
                return
            }

            downloadFraction = nil
            statusMessage = "下载完成，正在校验 SHA-256 与 Apple 公证安装器签名…"
            let actualHash = try Self.sha256Hex(of: pkgURL)
            guard actualHash == manifest.pkg_sha256.lowercased() else {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "安全拦截：安装包 SHA-256 校验不匹配。"
                return
            }

            guard Self.verifyPkgSignature(pkgURL: pkgURL) else {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "安全拦截：Developer ID Installer 签名校验未通过。"
                return
            }

            // Open the SHA-256 + Developer ID verified `.pkg` in macOS native Installer.app, which
            // natively supports Touch ID / Apple Watch authentication (unlike legacy AppleScript
            // `osascript ... with administrator privileges` which only accepts typed passwords!).
            statusMessage = "已通过安全校验，正在打开 macOS 安装器（支持 Touch ID 指纹授权）…"
            let opened = NSWorkspace.shared.open(pkgURL)
            if !opened {
                statusMessage = "无法自动打开安装器，请手动双击：\(pkgURL.path)"
            }
        } catch {
            try? FileManager.default.removeItem(at: workDir)
            statusMessage = "下载更新失败：\(error.localizedDescription)"
        }
    }

    /// Downloads, verifies (`SHA-256`), and hot-swaps the independent Tier-1 base neural model pack
    /// into `~/Library/Application Support/Chime/neural` without reinstalling `Chime.app`.
    public func installOrUpdateBaseModel(onCompleted: @escaping @MainActor () -> Void = {}) {
        guard !isUpdatingBaseModel else { return }
        isUpdatingBaseModel = true

        Task { @MainActor in
            defer {
                isUpdatingBaseModel = false
                downloadFraction = nil
            }
            if latestManifest == nil {
                await refreshManifest(userInitiated: true)
            }
            guard let manifest = latestManifest,
                  let urlStr = manifest.base_model_url,
                  let url = URL(string: urlStr),
                  let expectedSha = manifest.base_model_sha256?.lowercased(),
                  !expectedSha.isEmpty
            else {
                statusMessage = "当前清单未提供独立基础模型下载地址。"
                return
            }

            let targetVer = manifest.effectiveBaseModelVersion
            let labelPrefix = "正在下载基础神经模型 v\(targetVer)"
            downloadFraction = 0.0
            statusMessage = "\(labelPrefix)…"
            let workDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("chime-base-model-\(UUID().uuidString)", isDirectory: true)

            do {
                let fm = FileManager.default
                try fm.createDirectory(at: workDir, withIntermediateDirectories: true)
                let zipURL = workDir.appendingPathComponent("base-model.zip")
                let resp = try await downloadWithLiveProgress(
                    from: url,
                    to: zipURL,
                    labelPrefix: labelPrefix,
                    fallbackTotalBytes: manifest.base_model_bytes,
                    timeoutSeconds: 900
                )
                guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                    try? fm.removeItem(at: workDir)
                    statusMessage = "下载基础模型失败（HTTP 状态异常）。"
                    return
                }

                downloadFraction = nil
                statusMessage = "下载完成，正在校验基础模型 SHA-256…"
                let actualSha = try Self.sha256Hex(of: zipURL)
                guard actualSha == expectedSha else {
                    try? fm.removeItem(at: workDir)
                    statusMessage = "安全拦截：基础模型 SHA-256 校验未通过。"
                    return
                }

                let unpackDir = workDir.appendingPathComponent("unpacked", isDirectory: true)
                try fm.createDirectory(at: unpackDir, withIntermediateDirectories: true)
                guard Self.runProcess("/usr/bin/ditto", ["-x", "-k", zipURL.path, unpackDir.path]).exitCode == 0 else {
                    try? fm.removeItem(at: workDir)
                    statusMessage = "解压基础模型失败。"
                    return
                }

                let candidateDir: URL
                if fm.fileExists(atPath: unpackDir.appendingPathComponent("model.safetensors").path) {
                    candidateDir = unpackDir
                } else if let nested = (try? fm.contentsOfDirectory(
                    at: unpackDir,
                    includingPropertiesForKeys: [.isDirectoryKey],
                    options: [.skipsHiddenFiles]
                ))?.first(where: { fm.fileExists(atPath: $0.appendingPathComponent("model.safetensors").path) }) {
                    candidateDir = nested
                } else {
                    try? fm.removeItem(at: workDir)
                    statusMessage = "基础模型压缩包缺少 model.safetensors。"
                    return
                }

                let dstDir = Self.userNeuralDirectory
                try fm.createDirectory(at: dstDir.deletingLastPathComponent(), withIntermediateDirectories: true)
                let staging = dstDir.deletingLastPathComponent()
                    .appendingPathComponent(".neural-new-\(UUID().uuidString)", isDirectory: true)
                try fm.moveItem(at: candidateDir, to: staging)
                Self.writeBaseModelVersion(targetVer, to: staging)

                let backup = dstDir.deletingLastPathComponent()
                    .appendingPathComponent(".neural-old-\(UUID().uuidString)", isDirectory: true)
                if fm.fileExists(atPath: dstDir.path) {
                    try fm.moveItem(at: dstDir, to: backup)
                }
                do {
                    try fm.moveItem(at: staging, to: dstDir)
                } catch {
                    try? fm.moveItem(at: backup, to: dstDir)
                    throw error
                }
                try? fm.removeItem(at: backup)
                try? fm.removeItem(at: workDir)

                ChimeEngineBridge.shared.reloadAssets()
                installedBaseModelVersion = targetVer
                availableBaseModelUpdate = nil
                statusMessage = "基础神经模型已热更新至 v\(targetVer)，无需重启立即生效！"
                onCompleted()
            } catch {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "更新基础模型失败：\(error.localizedDescription)"
            }
        }
    }

    /// Downloads, verifies (`SHA-256`), and hot-mounts an official `.imepack` cartridge with zero restart.
    public func installOrUpdateOfficialPack(packId: String, onCompleted: @escaping @MainActor () -> Void) {
        guard activePackDownloadId == nil else { return }
        activePackDownloadId = packId

        Task { @MainActor in
            defer { activePackDownloadId = nil }
            if latestManifest == nil {
                await refreshManifest(userInitiated: true)
            }
            guard let manifest = latestManifest else {
                statusMessage = "无法获取官方词包校验清单，请检查网络连接。"
                return
            }
            if await downloadAndInstallOfficialPack(packId: packId, manifest: manifest) {
                onCompleted()
            }
        }
    }

    @discardableResult
    private func downloadAndInstallOfficialPack(packId: String, manifest: ChimeReleaseManifest) async -> Bool {
        let expectedSha: String
        switch packId {
        case "classics-poetry":
            expectedSha = manifest.classics_sha256.lowercased()
        case "tech-developer":
            expectedSha = manifest.tech_sha256.lowercased()
        default:
            statusMessage = "未知的官方扩展词包：\(packId)"
            return false
        }

        let packVer = manifest.effectivePacksVersion
        let packTag = manifest.effectivePacksReleaseTag
        guard let url = URL(string: "https://github.com/tyrchen/chime/releases/download/\(packTag)/\(packId).imepack.zip") else {
            return false
        }

        statusMessage = "正在下载扩展包 \(packId) (v\(packVer))…"
        let session = Self.makeZeroTelemetrySession()
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-pack-\(UUID().uuidString)", isDirectory: true)

        do {
            try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
            let (tmpFile, resp) = try await session.download(from: url)
            guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "下载扩展包 \(packId) 失败。"
                return false
            }

            let zipURL = workDir.appendingPathComponent("\(packId).imepack.zip")
            try FileManager.default.moveItem(at: tmpFile, to: zipURL)

            let actualSha = try Self.sha256Hex(of: zipURL)
            guard actualSha == expectedSha else {
                try? FileManager.default.removeItem(at: workDir)
                statusMessage = "安全拦截：\(packId) 的 SHA-256 校验未通过。"
                return false
            }

            let imported = ChimeEngineBridge.shared.importAsset(url: zipURL)
            try? FileManager.default.removeItem(at: workDir)

            if imported >= 0 {
                CoreMLStatefulReranker.shared.loadInstalledModelIfPresent()
                statusMessage = "已安装并热挂载 \(packId) (v\(packVer))，无需重启立即生效！"
                return true
            } else {
                statusMessage = "挂载扩展包 \(packId) 失败。"
                return false
            }
        } catch {
            try? FileManager.default.removeItem(at: workDir)
            statusMessage = "下载扩展包失败：\(error.localizedDescription)"
            return false
        }
    }

    // MARK: - Cryptographic & Semver Helpers

    public nonisolated static func isVersionNewer(_ candidate: String, than baseline: String) -> Bool {
        let parse: (String) -> [Int] = { raw in
            raw.trimmingCharacters(in: CharacterSet(charactersIn: "vV \t\n"))
                .split(separator: "-")
                .first
                .map { $0.split(separator: ".").map { Int($0) ?? 0 } } ?? [0]
        }
        let a = parse(candidate)
        let b = parse(baseline)
        let n = max(a.count, b.count)
        for idx in 0..<n {
            let av = idx < a.count ? a[idx] : 0
            let bv = idx < b.count ? b[idx] : 0
            if av != bv {
                return av > bv
            }
        }
        return false
    }

    private nonisolated static func makeZeroTelemetrySession() -> URLSession {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.httpShouldSetCookies = false
        cfg.httpCookieAcceptPolicy = .never
        cfg.urlCache = nil
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.timeoutIntervalForRequest = 20
        cfg.timeoutIntervalForResource = 180
        ChimeNetworkProxy.apply(to: cfg)
        return URLSession(configuration: cfg)
    }

    private nonisolated static func sha256Hex(of fileURL: URL) throws -> String {
        let data = try Data(contentsOf: fileURL, options: .mappedIfSafe)
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private nonisolated static func verifyAppCodeSignature(appURL: URL) -> Bool {
        guard FileManager.default.fileExists(atPath: appURL.path) else { return false }
        let strict = runProcess("/usr/bin/codesign", ["--verify", "--deep", "--strict", appURL.path])
        guard strict.exitCode == 0 else { return false }

        let info = runProcess("/usr/bin/codesign", ["-dv", appURL.path])
        let combined = info.stdout + "\n" + info.stderr
        return combined.contains("TeamIdentifier=\(expectedTeamId)")
            && combined.contains("Identifier=\(expectedBundleId)")
    }

    private nonisolated static func verifyPkgSignature(pkgURL: URL) -> Bool {
        let res = runProcess("/usr/sbin/pkgutil", ["--check-signature", pkgURL.path])
        guard res.exitCode == 0 else { return false }
        return res.stdout.contains("(\(expectedTeamId))")
    }

    private nonisolated static func runProcess(_ executable: String, _ args: [String]) -> (exitCode: Int32, stdout: String, stderr: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = args
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        do {
            try proc.run()
            proc.waitUntilExit()
            let outStr = String(data: outPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            let errStr = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            return (proc.terminationStatus, outStr, errStr)
        } catch {
            return (-1, "", error.localizedDescription)
        }
    }
}
