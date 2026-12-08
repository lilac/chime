import SwiftUI
import UniformTypeIdentifiers

private extension UTType {
    static let chimeSync = UTType(exportedAs: "app.tyrchen.chime.sync", conformingTo: .json)
}

/// Clean, consumer-focused Settings screen (`v2`):
/// - Plain human language for everyday typing, voice, and Mac sync preferences.
/// - Fuzzy Pinyin (default ALL OFF) and engineering diagnostics tucked cleanly into sub-screens.
struct SettingsView: View {
    @Binding var settings: ChimeSharedSettings
    @ObservedObject var microModelStore: MicroModelStore
    let voiceModelStore: VoiceModelStore
    var syncGeneration: Int = 0
    var onOpenDictation: (() -> Void)?

    @State private var cloudSync = CloudSyncManager.shared
    @State private var showSyncImporter: Bool = false
    @State private var syncStatusMessage: String?
    @State private var syncStatusIsError: Bool = false
    @State private var exportedSyncURL: URL?

    private var enabledFuzzyCount: Int {
        [
            settings.fuzzyZzh, settings.fuzzyCch, settings.fuzzySsh,
            settings.fuzzyNl, settings.fuzzyFh, settings.fuzzyRl,
            settings.fuzzyAnAng, settings.fuzzyEnEng, settings.fuzzyInIng,
            settings.fuzzyIanIang, settings.fuzzyUanUang,
        ].filter { $0 }.count
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("输入与手感") {
                    Picker("输入方案", selection: $settings.scheme) {
                        ForEach(ChimePinyinScheme.allCases) { scheme in
                            Text(scheme.displayName).tag(scheme)
                        }
                    }

                    Toggle("顶排上滑输入数字（q–p → 1–0）", isOn: $settings.swipeUpNumbers)
                    Toggle("中下排上滑输入高频符号（含分词符 '）", isOn: $settings.swipeUpSymbols)
                    Toggle("括号与引号成对补全并光标居中", isOn: $settings.autoPairBrackets)
                    Picker("单手键盘模式", selection: $settings.oneHandedMode) {
                        ForEach(ChimeOneHandedMode.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    Toggle("空闲栏剪贴板快捷粘贴", isOn: $settings.clipboardQuickPaste)
                    Toggle("中英自动空格", isOn: $settings.panguSpacing)
                    Toggle("中文智能标点（，。）", isOn: $settings.chinesePunctuation)
                    Toggle("按键轻度触感", isOn: $settings.hapticsEnabled)
                    Toggle("Emoji 候选联想", isOn: $settings.emojiSuggestions)

                    NavigationLink {
                        FuzzyPinyinSettingsView(settings: $settings)
                    } label: {
                        HStack {
                            Text("模糊音")
                            Spacer()
                            Text(enabledFuzzyCount == 0 ? "已关闭" : "已开 \(enabledFuzzyCount) 项")
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .onChange(of: settings) { _, _ in
                    settings.save()
                }

                Section {
                    Toggle("启用离线语音", isOn: $settings.voiceEnabled)

                    if settings.voiceEnabled {
                        Picker("识别模式", selection: $settings.voiceEngineMode) {
                            ForEach(ChimeVoiceEngineMode.allCases) { mode in
                                Text(mode.displayName).tag(mode)
                            }
                        }

                        Picker("文本润色", selection: $settings.voiceOutputStyle) {
                            Text("轻度顺滑（推荐）").tag("light_clean")
                            Text("书面精修").tag("written_polish")
                            Text("原始逐字").tag("raw")
                        }

                        if settings.voiceEngineMode == .qwen3Pro {
                            NavigationLink {
                                VoiceSettingsView(
                                    settings: $settings,
                                    modelStore: voiceModelStore,
                                    onOpenDictation: { onOpenDictation?() }
                                )
                            } label: {
                                HStack {
                                    Text("双语增强模型包")
                                    Spacer()
                                    Text(voiceModelStore.isModelReady ? "已就绪" : "待下载")
                                        .foregroundStyle(voiceModelStore.isModelReady ? .green : .orange)
                                }
                            }
                        }
                    }
                } header: {
                    Text("离线语音")
                } footer: {
                    Text(settings.voiceEngineMode.subtitle)
                }

                Section {
                    Toggle(
                        "iCloud 自动同步（Mac ↔ iPhone）",
                        isOn: Binding(
                            get: { cloudSync.isEnabled },
                            set: { cloudSync.isEnabled = $0 }
                        )
                    )

                    if cloudSync.isEnabled {
                        Button {
                            cloudSync.syncNow()
                        } label: {
                            HStack {
                                Text("立即同步")
                                Spacer()
                                if cloudSync.isSyncing {
                                    ProgressView()
                                } else if let lastSync = cloudSync.lastSyncDate {
                                    Text(lastSync.formatted(date: .omitted, time: .shortened))
                                        .font(.footnote)
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                        .disabled(cloudSync.isSyncing)
                    }

                    if !cloudSync.lastStatusMessage.isEmpty && cloudSync.lastStatusIsError {
                        Label(cloudSync.lastStatusMessage, systemImage: "exclamationmark.triangle.fill")
                            .font(.footnote)
                            .foregroundStyle(.orange)
                    }

                    Button("导入词库包 (.chimesync)") {
                        showSyncImporter = true
                    }

                    if let exportURL = exportedSyncURL {
                        ShareLink(item: exportURL) {
                            Text("导出个人词库到 Mac")
                        }
                    }

                    if let msg = syncStatusMessage {
                        Label(msg, systemImage: syncStatusIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                            .font(.footnote)
                            .foregroundStyle(syncStatusIsError ? .orange : .green)
                    }
                } header: {
                    Text("个人词库同步")
                } footer: {
                    Text("仅同步个人常用词与连词习惯，不包含任何聊天记录或录音。")
                }

                Section {
                    NavigationLink("高级设置与诊断") {
                        AdvancedDiagnosticsView(
                            settings: $settings,
                            microModelStore: microModelStore,
                            voiceModelStore: voiceModelStore,
                            syncGeneration: syncGeneration,
                            onOpenDictation: onOpenDictation
                        )
                    }
                }
            }
            .navigationTitle("设置")
            .onAppear {
                prepareExportSnapshot()
                voiceModelStore.refreshInstalledState()
            }
            .onChange(of: syncGeneration) { _, _ in
                prepareExportSnapshot()
            }
            .onChange(of: cloudSync.syncCompletedGeneration) { _, _ in
                prepareExportSnapshot()
            }
            .fileImporter(
                isPresented: $showSyncImporter,
                allowedContentTypes: [.chimeSync, .json],
                allowsMultipleSelection: false
            ) { result in
                handleImportedSyncFile(result)
            }
        }
    }

    private func prepareExportSnapshot() {
        let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.settings")
        guard let data = bridge.exportUserSyncData() else {
            exportedSyncURL = nil
            return
        }
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd"
        let filename = "Chime-iPhone-\(formatter.string(from: Date())).chimesync"
        let outURL = FileManager.default.temporaryDirectory.appendingPathComponent(filename)
        do {
            try data.write(to: outURL, options: .atomic)
            exportedSyncURL = outURL
        } catch {
            exportedSyncURL = nil
        }
    }

    private func handleImportedSyncFile(_ result: Result<[URL], Error>) {
        switch result {
        case .failure(let error):
            syncStatusIsError = true
            syncStatusMessage = "选择文件失败：\(error.localizedDescription)"
        case .success(let urls):
            guard let url = urls.first else { return }
            let accessed = url.startAccessingSecurityScopedResource()
            defer {
                if accessed { url.stopAccessingSecurityScopedResource() }
            }
            do {
                let data = try Data(contentsOf: url)
                let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.sync")
                if let report = bridge.importUserSyncData(data) {
                    syncStatusIsError = false
                    syncStatusMessage = "已合并 \(report.habitsMerged) 条常用词、\(report.bigramsMerged) 条连词"
                    prepareExportSnapshot()
                } else {
                    syncStatusIsError = true
                    syncStatusMessage = "文件格式无效，请选择 .chimesync 文件。"
                }
            } catch {
                syncStatusIsError = true
                syncStatusMessage = "读取失败：\(error.localizedDescription)"
            }
        }
    }
}

/// Dedicated sub-screen for optional regional fuzzy Pinyin rules (all OFF by default for speed & accuracy).
private struct FuzzyPinyinSettingsView: View {
    @Binding var settings: ChimeSharedSettings

    var body: some View {
        Form {
            Section {
                Toggle("z ↔ zh", isOn: $settings.fuzzyZzh)
                Toggle("c ↔ ch", isOn: $settings.fuzzyCch)
                Toggle("s ↔ sh", isOn: $settings.fuzzySsh)
                Toggle("n ↔ l", isOn: $settings.fuzzyNl)
                Toggle("f ↔ h", isOn: $settings.fuzzyFh)
                Toggle("r ↔ l", isOn: $settings.fuzzyRl)
            } header: {
                Text("声母模糊音")
            }

            Section {
                Toggle("an ↔ ang", isOn: $settings.fuzzyAnAng)
                Toggle("en ↔ eng", isOn: $settings.fuzzyEnEng)
                Toggle("in ↔ ing", isOn: $settings.fuzzyInIng)
                Toggle("ian ↔ iang", isOn: $settings.fuzzyIanIang)
                Toggle("uan ↔ uang", isOn: $settings.fuzzyUanUang)
            } header: {
                Text("韵母模糊音")
            } footer: {
                Text("标准普通话用户建议全部关闭，以获得最快的打字响应与最高的候选精准度。")
            }
        }
        .navigationTitle("模糊音设置")
        .navigationBarTitleDisplayMode(.inline)
        .onChange(of: settings) { _, _ in
            settings.save()
        }
    }
}

/// Engineering & power-user diagnostics tucked cleanly away from the main Settings screen.
private struct AdvancedDiagnosticsView: View {
    @Binding var settings: ChimeSharedSettings
    @ObservedObject var microModelStore: MicroModelStore
    let voiceModelStore: VoiceModelStore
    var syncGeneration: Int = 0
    var onOpenDictation: (() -> Void)?

    @State private var engineStatus: ChimeEngineStatus?
    @State private var showClearHabitsConfirm: Bool = false
    @State private var clearedNotice: Bool = false
    @State private var calibrationResetNotice: Bool = false

    var body: some View {
        Form {
            Section("其他输入偏好") {
                Toggle("离线颜文字联想", isOn: $settings.kaomojiSuggestions)
                    .onChange(of: settings.kaomojiSuggestions) { _, _ in settings.save() }

                Button("重置 2D 触控偏移校准") {
                    let defaults = ChimeAppGroup.sharedDefaults
                    defaults.removeObject(forKey: "touchCalibrationV1")
                    defaults.synchronize()
                    ChimeDarwinNotifier.post(ChimeAppGroup.settingsChangedNotificationName)
                    calibrationResetNotice = true
                }

                if calibrationResetNotice {
                    Label("已恢复默认按键中心", systemImage: "checkmark.circle.fill")
                        .font(.footnote)
                        .foregroundStyle(.green)
                }
            }

            Section("本地模型管理") {
                if !microModelStore.isSupportedOnCurrentOS {
                    Text("神经整句重排需要 iOS 18 及以上系统。")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                } else {
                    switch microModelStore.state {
                    case .notInstalled:
                        Button("下载神经整句重排模型 (~6 MB)") {
                            Task { await microModelStore.startDownload() }
                        }
                    case .checkingManifest:
                        HStack { ProgressView(); Text("检查更新中…").foregroundStyle(.secondary) }
                    case .downloading(let progress, _, _):
                        VStack(alignment: .leading, spacing: 6) {
                            ProgressView(value: progress)
                            HStack {
                                Text("下载中 \(Int(progress * 100))%").font(.footnote).foregroundStyle(.secondary)
                                Spacer()
                                Button("取消") { microModelStore.cancelDownload() }.font(.footnote)
                            }
                        }
                    case .verifyingSHA256:
                        HStack { ProgressView(); Text("校验完整性…").foregroundStyle(.secondary) }
                    case .extracting:
                        HStack { ProgressView(); Text("安装中…").foregroundStyle(.secondary) }
                    case .installed(let version, _):
                        LabeledContent("神经整句重排", value: "v\(version) (\(microModelStore.formattedDiskUsage))")
                        Button("移除神经重排模型", role: .destructive) {
                            microModelStore.deleteInstalledModel()
                        }
                    case .failed(let message):
                        Text(message).font(.footnote).foregroundStyle(.orange)
                        Button("重试下载") { Task { await microModelStore.startDownload() } }
                    }
                }

                NavigationLink {
                    VoiceSettingsView(
                        settings: $settings,
                        modelStore: voiceModelStore,
                        onOpenDictation: { onOpenDictation?() }
                    )
                } label: {
                    LabeledContent("离线双语语音包", value: voiceModelStore.isModelReady ? "已安装" : "未安装 (0 字节)")
                }
            }

            Section("离线词库状态") {
                if let status = engineStatus {
                    LabeledContent("拼音索引键", value: "\(status.pinyinKeys)")
                    LabeledContent("内置词条数", value: "\(status.wordEntries)")
                    LabeledContent("个人已学习惯", value: "\(status.learnedHabits)")
                }

                Button("清空本地学习习惯", role: .destructive) {
                    showClearHabitsConfirm = true
                }

                if clearedNotice {
                    Label("已清空本地学习记录", systemImage: "checkmark.circle.fill")
                        .font(.footnote)
                        .foregroundStyle(.green)
                }
            }

            Section("版本信息") {
                let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.28.4"
                let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "-"
                LabeledContent("版本号", value: "v\(version) (\(build))")
            }
        }
        .navigationTitle("高级设置与诊断")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.settings")
            engineStatus = bridge.status()
            microModelStore.refreshInstalledState()
        }
        .task {
            await microModelStore.fetchManifest()
        }
        .confirmationDialog("确认清空本地个人习惯？", isPresented: $showClearHabitsConfirm, titleVisibility: .visible) {
            Button("清空全部个人习惯", role: .destructive) {
                let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.settings")
                bridge.clearUserHabits()
                clearedNotice = true
                engineStatus = bridge.status()
            }
            Button("取消", role: .cancel) {}
        }
    }
}
