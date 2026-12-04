import SwiftUI

/// Host application entry point for Chime on iOS (`v2`).
///
/// Clean 2-tab consumer layout:
/// - **Chime**: Adaptive setup status + instant offline voice & typing note pad.
/// - **设置**: Plain-language keyboard, voice, and Mac sync preferences (engineering diagnostics
///   tucked cleanly into a sub-screen).
@main
struct ChimeIOSApp: App {
    @Environment(\.scenePhase) private var scenePhase
    @State private var settings = ChimeSharedSettings.load()
    @State private var modelStore = VoiceModelStore()
    @StateObject private var microModelStore = MicroModelStore()
    @State private var showDictationSheet = false
    @State private var autoStartDictation = false
    @State private var keepaliveModeBanner = false
    @State private var scratchpadText = ""
    @State private var syncAlertTitle = ""
    @State private var syncAlertMessage = ""
    @State private var showSyncAlert = false
    @State private var syncGeneration = 0

    var body: some Scene {
        WindowGroup {
            TabView {
                SetupView(
                    scratchpadText: $scratchpadText,
                    settings: settings,
                    modelStore: modelStore,
                    onOpenDictation: {
                        keepaliveModeBanner = false
                        autoStartDictation = true
                        showDictationSheet = true
                    }
                )
                .tabItem {
                    Label("Chime", systemImage: "keyboard.fill")
                }

                SettingsView(
                    settings: $settings,
                    microModelStore: microModelStore,
                    voiceModelStore: modelStore,
                    syncGeneration: syncGeneration,
                    onOpenDictation: {
                        keepaliveModeBanner = false
                        autoStartDictation = false
                        showDictationSheet = true
                    }
                )
                .tabItem {
                    Label("设置", systemImage: "gearshape.fill")
                }
            }
            .sheet(isPresented: $showDictationSheet) {
                DictationSheetView(
                    modelStore: modelStore,
                    settings: settings,
                    autoStart: autoStartDictation,
                    keepaliveHintVisible: keepaliveModeBanner,
                    onCommittedLocally: { text in
                        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !trimmed.isEmpty else { return }
                        if !scratchpadText.isEmpty && !scratchpadText.hasSuffix("\n") {
                            scratchpadText.append("\n")
                        }
                        scratchpadText.append(trimmed)
                    }
                )
            }
            .alert(syncAlertTitle, isPresented: $showSyncAlert) {
                Button("好的", role: .cancel) {}
            } message: {
                Text(syncAlertMessage)
            }
            .onOpenURL { url in
                handleIncomingURL(url)
            }
            .onChange(of: scenePhase) { _, newPhase in
                if newPhase == .active {
                    settings = ChimeSharedSettings.load()
                    CloudSyncManager.shared.syncIfEnabled()
                    Task { await microModelStore.autoCheckAndInstallIfNeeded() }
                } else if newPhase == .background {
                    CloudSyncManager.shared.scheduleBackgroundRefresh()
                    BackgroundVoiceDaemon.shared.resumeKeepaliveIfNeeded()
                }
            }
            .task {
                CloudSyncManager.shared.syncIfEnabled()
                if VoiceHotwordsStore.load().isEmpty {
                    let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.ios")
                    bridge.refreshSharedVoiceHotwords()
                }
                await microModelStore.autoCheckAndInstallIfNeeded()
            }
        }
    }

    private func handleIncomingURL(_ url: URL) {
        if url.isFileURL {
            importSyncFileURL(url)
            return
        }
        guard url.scheme?.lowercased() == "chime" else { return }
        if url.host?.lowercased() == "dictate" || url.path.lowercased().contains("dictate") {
            settings = ChimeSharedSettings.load()
            let comps = URLComponents(url: url, resolvingAgainstBaseURL: false)
            let isKeepalive = comps?.queryItems?.first(where: { $0.name == "mode" })?.value == "keepalive"
            keepaliveModeBanner = isKeepalive
            autoStartDictation = true
            showDictationSheet = true
        }
    }

    private func importSyncFileURL(_ url: URL) {
        let accessed = url.startAccessingSecurityScopedResource()
        defer {
            if accessed {
                url.stopAccessingSecurityScopedResource()
            }
            if url.path.contains("/Documents/Inbox/") {
                try? FileManager.default.removeItem(at: url)
            }
        }
        do {
            let data = try Data(contentsOf: url)
            let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.sync")
            if let report = bridge.importUserSyncData(data) {
                bridge.refreshSharedVoiceHotwords()
                syncGeneration += 1
                syncAlertTitle = "个人词库同步完成"
                syncAlertMessage = "已无损合并 \(report.habitsMerged) 条常用词、\(report.bigramsMerged) 条连词习惯（当前共 \(report.totalHabits) 条），键盘已立即生效。"
            } else {
                syncAlertTitle = "导入失败"
                syncAlertMessage = "文件不是有效的 Chime 词库同步包（.chimesync）。"
            }
        } catch {
            syncAlertTitle = "读取同步文件失败"
            syncAlertMessage = error.localizedDescription
        }
        showSyncAlert = true
    }
}
