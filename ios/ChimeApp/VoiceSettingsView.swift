import SwiftUI

/// Offline voice settings view (`DES-359 §5`):
/// - Disabled by default (`0 bytes` bundled weights in `.ipa`)
/// - On-demand download of `chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip` with streaming SHA-256 verification
/// - 1-click "删除全部语音权重（归零 0 字节）" cleanup
struct VoiceSettingsView: View {
    @Binding var settings: ChimeSharedSettings
    let modelStore: VoiceModelStore
    let onOpenDictation: () -> Void

    @State private var showPurgeConfirm: Bool = false

    var body: some View {
        Form {
                Section {
                    Toggle("启用 100% 离线语音输入", isOn: $settings.voiceEnabled)
                        .onChange(of: settings.voiceEnabled) { _, _ in
                            settings.save()
                        }

                    Picker("输出润色风格", selection: $settings.voiceOutputStyle) {
                        Text("轻度顺滑（默认）").tag("light_clean")
                        Text("书面精修").tag("written_polish")
                        Text("原始逐字").tag("raw")
                    }
                    .disabled(!settings.voiceEnabled)
                    .onChange(of: settings.voiceOutputStyle) { _, _ in
                        settings.save()
                    }
                } header: {
                    Text("端侧离线语音（默认关闭 · 安装包零权重）")
                } footer: {
                    Text("遵循最小体量与零隐私上传原则：关闭状态下不占用任何存储空间；录音与识别完全在本地主 App 前台完成，通过 App Group 原子回填至原应用。")
                }

                Section("离线模型包（Qwen3-ASR-0.6B a4e8d4）") {
                    modelStatusRow

                    if let manifest = modelStore.manifest {
                        LabeledContent("清单版本", value: "v\(manifest.voiceModelVersion ?? manifest.version)")
                        if let bytes = manifest.voicePackBytes, bytes > 0 {
                            LabeledContent("下载包体量", value: formatBytes(bytes))
                        }
                        if let sha = manifest.voicePackSHA256, !sha.isEmpty {
                            LabeledContent("SHA-256") {
                                Text("\(sha.prefix(12))…\(sha.suffix(8))")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }

                    LabeledContent("当前语音权重占用") {
                        Text(modelStore.installedDiskBytes == 0 ? "0 字节" : formatBytes(modelStore.installedDiskBytes))
                            .font(.body.monospacedDigit())
                            .foregroundStyle(modelStore.installedDiskBytes == 0 ? .secondary : .primary)
                    }

                    actionButtons
                }

                Section {
                    Button {
                        onOpenDictation()
                    } label: {
                        Label("打开前台语音听写测试面板", systemImage: "mic.badge.plus")
                    }
                } footer: {
                    Text("在键盘工具栏点击 🎙️ 按钮时，会通过 chime://dictate 呼起此面板完成听写，切回原应用自动上屏。密码输入框内会自动禁用语音。")
                }
            }
            .navigationTitle("双语增强模型包")
            .navigationBarTitleDisplayMode(.inline)
            .task {
                modelStore.refreshInstalledState()
                if modelStore.manifest == nil {
                    await modelStore.fetchManifest()
                }
            }
            .onChange(of: modelStore.isModelReady) { wasReady, isNowReady in
                if !wasReady && isNowReady {
                    settings.voiceEnabled = true
                    settings.voiceEngineMode = .qwen3Pro
                    settings.save()
                }
            }
            .confirmationDialog(
                "确认彻底删除全部离线语音权重？",
                isPresented: $showPurgeConfirm,
                titleVisibility: .visible
            ) {
                Button("删除全部权重（归零 0 字节）", role: .destructive) {
                    modelStore.deleteAllVoiceWeights()
                    settings.voiceEngineMode = .appleOnDevice
                    settings.save()
                }
                Button("取消", role: .cancel) {}
            } message: {
                Text("将彻底移除本地双语语音模型包，恢复为 0 字节占用；离线语音仍可通过极速端侧流式模式正常使用。")
            }
    }

    @ViewBuilder
    private var modelStatusRow: some View {
        switch modelStore.state {
        case .notInstalled:
            Label("未安装（当前占用 0 字节）", systemImage: "icloud.and.arrow.down")
                .foregroundStyle(.secondary)
        case .checkingManifest:
            HStack(spacing: 10) {
                ProgressView()
                Text("正在拉取 releases-manifest.json…")
            }
        case .downloading(let progress, let downloaded, let total):
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("正在下载语音模型…")
                    Spacer()
                    Text("\(Int(progress * 100))%")
                        .font(.caption.monospacedDigit())
                }
                ProgressView(value: progress)
                Text("\(formatBytes(downloaded)) / \(formatBytes(total))")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            .padding(.vertical, 4)
        case .verifyingSHA256:
            HStack(spacing: 10) {
                ProgressView()
                Text("正在流式校验 SHA-256 完整性…")
            }
        case .extracting:
            HStack(spacing: 10) {
                ProgressView()
                Text("正在解压至 App Group 共享目录…")
            }
        case .installed(let version, let diskBytes):
            HStack {
                Label("已安装并通过 SHA-256 校验 (v\(version))", systemImage: "checkmark.seal.fill")
                    .foregroundStyle(.green)
                Spacer()
                Text(formatBytes(diskBytes))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        case .failed(let message):
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
        }
    }

    @ViewBuilder
    private var actionButtons: some View {
        switch modelStore.state {
        case .downloading:
            Button("取消下载", role: .destructive) {
                modelStore.cancelDownload()
            }
        case .verifyingSHA256, .extracting, .checkingManifest:
            EmptyView()
        default:
            Button {
                Task { await modelStore.startDownload() }
            } label: {
                Label(
                    modelStore.isModelReady ? "重新下载并校验语音模型" : "按需下载离线语音模型",
                    systemImage: "arrow.down.circle.fill"
                )
            }

            if modelStore.installedDiskBytes > 0 || modelStore.isModelReady {
                Button(role: .destructive) {
                    showPurgeConfirm = true
                } label: {
                    Label("删除全部语音权重（归零 0 字节）", systemImage: "trash.fill")
                }
            }
        }
    }

    private func formatBytes(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }
}
