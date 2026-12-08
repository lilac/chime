import AppKit
import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

/// Native macOS SwiftUI 4-Tab Preferences Window controller for Chime IME (aligned with Sogou &
/// Doubao usability conventions, with integrated zero-telemetry updater and `.imepack` store).
@MainActor
public final class ChimeSettingsWindowController {
    public static let shared = ChimeSettingsWindowController()

    private var window: NSWindow?

    private init() {}

    public func showWindow() {
        if let existing = window {
            existing.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let hosting = NSHostingController(rootView: ChimeSettingsView())
        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 680, height: 740),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.title = "Chime 输入法偏好设置"
        win.contentViewController = hosting
        win.minSize = NSSize(width: 660, height: 700)
        win.setContentSize(NSSize(width: 680, height: 740))
        win.center()
        win.isReleasedWhenClosed = false
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        self.window = win
    }

    public func presentImportOpenPanel() {
        let panel = NSOpenPanel()
        panel.title = "导入词库 (.scel / .bdict / .dict.yaml / .tsv) 或扩展卡带 (.imepack / .imepack.zip)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            _ = ChimeEngineBridge.shared.importAsset(url: url)
        }
    }

    public func presentTier2ModelFolderPanel() -> String? {
        let panel = NSOpenPanel()
        panel.title = "选择本地 MLX 4-bit Qwen3-Base 模型目录（含 config.json / vocab.json / merges.txt）"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            return url.path
        }
        return nil
    }
}

private enum SettingsTab: String, CaseIterable, Identifiable {
    case general = "常规与按键"
    case appearance = "排版与外观"
    case fuzzy = "模糊音"
    case lexicon = "词库与 AI"
    case voice = "语音输入"

    var id: String { rawValue }
}

struct ChimeSettingsView: View {
    @State private var selectedTab: SettingsTab = .general
    @State private var config: ChimeConfigDTO = ChimeEngineBridge.shared.getConfig() ?? .default
    @State private var status: ChimeStatusDTO? = ChimeEngineBridge.shared.getStatus()
    @State private var confirmClearHabits = false
    @State private var confirmCleanVoiceOnDisable = false
    @State private var confirmRemoveVoiceModel = false
    @State private var selectedVoiceTier: VoiceModelTier = VoiceModelManager.shared.installedTier
    @State private var syncStatusMessage: String?
    @State private var memoryReleaseNotice: String?
    @State private var micStatus: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .audio)
    @ObservedObject private var updater = ChimeUpdateManager.shared
    @ObservedObject private var voiceModels = VoiceModelManager.shared
    @ObservedObject private var cloudSync = CloudSyncManager.shared
    @ObservedObject private var rewriteManager = RewriteManager.shared

    var body: some View {
        VStack(spacing: 0) {
            Picker("", selection: $selectedTab) {
                ForEach(SettingsTab.allCases) { tab in
                    Text(tab.rawValue).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(maxWidth: 520)
            .padding(.horizontal, 20)
            .padding(.vertical, 12)

            Divider()

            Group {
                switch selectedTab {
                case .general:
                    generalAndShortcutsTab
                case .appearance:
                    typographyAndAppearanceTab
                case .fuzzy:
                    fuzzyPinyinTab
                case .lexicon:
                    lexiconAndModelTab
                case .voice:
                    voiceInputTab
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(minWidth: 660, idealWidth: 680, minHeight: 700, idealHeight: 740)
        .onAppear {
            status = ChimeEngineBridge.shared.getStatus()
            micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
            voiceModels.refresh()
            updater.ensureManifestLoadedQuietly()
        }
        .onChange(of: config) { _, newValue in
            ChimeEngineBridge.shared.setConfig(newValue)
            status = ChimeEngineBridge.shared.getStatus()
        }
        .alert("确认清空已学习的个人习惯词频？", isPresented: $confirmClearHabits) {
            Button("清空", role: .destructive) {
                ChimeEngineBridge.shared.clearUserHabits()
                status = ChimeEngineBridge.shared.getStatus()
            }
            Button("取消", role: .cancel) {}
        } message: {
            Text("这将清除本地 SQLite 中记录的个人选词偏好与退格纠偏记录，静态核心词库与扩展模型包不受影响。")
        }
    }

    private var generalAndShortcutsTab: some View {
        Form {
            Section("输入方案") {
                Picker("拼音方案", selection: $config.scheme) {
                    Text("全拼（支持超级简拼与自动纠错）").tag("full")
                    Text("小鹤双拼").tag("xiaohe")
                    Text("自然码双拼").tag("ziranma")
                    Text("微软双拼").tag("microsoft")
                }
            }

            Section("中英文切换习惯（对齐搜狗 / 豆包输入法）") {
                Picker("中英切换快捷键", selection: $config.english_toggle_key) {
                    Text("Shift（左 / 右 Shift 均可，默认推荐）").tag("both_shift")
                    Text("仅左 Shift").tag("left_shift")
                    Text("仅右 Shift").tag("right_shift")
                    Text("Caps Lock 大写锁定键").tag("caps_lock")
                    Text("关闭内部快捷键（仅使用系统切换键）").tag("none")
                }
                Picker("正在输入拼音时按 Shift", selection: $config.shift_commit_mode) {
                    Text("上屏已输入的英文字母，并切换至英文模式").tag("commit_and_toggle")
                    Text("仅上屏英文字母，保持中文输入状态").tag("commit_keep_chinese")
                }
                Toggle("中文模式下大写字母开头直接输入英文（如 Hello、MacBook）", isOn: $config.uppercase_triggers_english)
                Toggle("英文拼写自动纠错（支持中文混输与 En 英文模式，按退格键 ⌫ 一键撤回）", isOn: $config.english_auto_correct)
                Toggle("切换中英文或全半角标点时在光标旁显示状态浮窗（中 / En）", isOn: $config.show_status_toast)
            }

            Section("翻页与快速选词热键") {
                Grid(alignment: .leading, horizontalSpacing: 24, verticalSpacing: 8) {
                    GridRow {
                        Toggle("减号 / 等号（- / =）翻页", isOn: $config.minus_equal_paging)
                        Toggle("方括号（[ / ]）翻页", isOn: $config.bracket_paging)
                    }
                    GridRow {
                        Toggle("逗号 / 句号（, / .）翻页（多页时）", isOn: $config.comma_period_paging)
                        Toggle("分号 / 单引号（; / '）选第 2 / 3 词", isOn: $config.semicolon_apostrophe_select)
                    }
                }
            }

            Section("版本与自动更新（零遥测 · SHA-256 + Apple 公证校验）") {
                HStack {
                    Text("当前版本：v\(updater.currentVersion)")
                        .fontWeight(.medium)
                    Spacer()
                    if updater.isChecking || updater.isUpdatingApp {
                        ProgressView()
                            .controlSize(.small)
                    }
                    if let upd = updater.availableAppUpdate {
                        Button("立即升级至 v\(upd.version)") {
                            updater.installAvailableAppUpdate()
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(updater.isUpdatingApp)
                    } else {
                        Button("检查更新") {
                            updater.checkForUpdatesInteractive(openSettingsWindow: false)
                        }
                        .disabled(updater.isChecking || updater.isUpdatingApp)
                    }
                }
                Toggle("自动检查更新（每 24 小时仅只读拉取静态版本号，零设备指纹与按键上传）", isOn: $config.auto_check_updates)
                TextField(
                    "下载与更新代理（可选）",
                    text: $config.network_proxy,
                    prompt: Text("留空跟随系统代理，如 http://127.0.0.1:7890 或 socks5://127.0.0.1:1080")
                )
                if !config.network_proxy.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    && ChimeNetworkProxy.proxyDictionary(from: config.network_proxy) == nil
                {
                    Text("代理格式无效：请填写 http://host:port 或 socks5://host:port。")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
                if let frac = updater.downloadFraction, updater.isUpdatingApp {
                    ProgressView(value: frac)
                        .progressViewStyle(.linear)
                }
                if !updater.statusMessage.isEmpty {
                    Text(updater.statusMessage)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
    }

    private var typographyAndAppearanceTab: some View {
        Form {
            Section("智能排版与标点") {
                Toggle("中英文与数字前后自动插入半角空格（如：我有 100 个、使用 Rust 开发）", isOn: $config.pangu_spacing)
                Toggle("中文状态下使用全角标点（自动豁免 3.14 小数点与 12:30 时间冒号，Ctrl+. 快速切换）", isOn: $config.chinese_punctuation)
                Toggle("日期与时间快捷展开（输入 rq/riqi/date、sj/shijian/time、xq/week 在候选栏直出，绝不抢占首选）", isOn: $config.date_time_shortcuts)
            }

            Section("表情与颜文字联想（100% 离线 · 绝不抢占首选）") {
                Toggle("候选栏联想 Emoji 表情（如：笑哭 → 😂、赞 → 👍，输入 biaoqing 浏览常用表情）", isOn: $config.emoji_suggestions)
                Toggle("候选栏联想颜文字（如：开心 → ヽ(✿ﾟ▽ﾟ)ノ，输入 yanwenzi 浏览全部）", isOn: $config.kaomoji_suggestions)
                Toggle("在终端与 IDE 中静默自动联想（手动输入 biaoqing / yanwenzi 仍可呼出）", isOn: $config.suppress_emoji_in_ide)
                    .disabled(!config.emoji_suggestions && !config.kaomoji_suggestions)
            }

            Section("候选栏外观") {
                VStack(alignment: .leading, spacing: 10) {
                    Text("配色主题（清淡素雅 · 自动适配深浅色模式）")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    LazyVGrid(
                        columns: [
                            GridItem(.flexible(), spacing: 10),
                            GridItem(.flexible(), spacing: 10),
                            GridItem(.flexible(), spacing: 10)
                        ],
                        spacing: 10
                    ) {
                        ForEach(CandidateThemePalette.allCases, id: \.rawValue) { palette in
                            let selected = config.candidate_theme == palette.rawValue
                            Button {
                                config.candidate_theme = palette.rawValue
                            } label: {
                                HStack(spacing: 8) {
                                    ZStack {
                                        Circle()
                                            .fill(
                                                (palette == .system || palette == .appleNative)
                                                    ? Color(nsColor: .windowBackgroundColor)
                                                    : Color(nsColor: palette.panelTint)
                                            )
                                            .frame(width: 22, height: 22)
                                            .overlay(
                                                Circle()
                                                    .stroke(Color(nsColor: palette.borderColor), lineWidth: 1)
                                            )
                                        Circle()
                                            .fill(Color(nsColor: palette.accentColor))
                                            .frame(width: 9, height: 9)
                                    }
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(palette.displayName)
                                            .font(.callout.weight(selected ? .semibold : .regular))
                                            .foregroundStyle(.primary)
                                        Text(palette.subtitle)
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer(minLength: 0)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 8)
                                .background(
                                    RoundedRectangle(cornerRadius: 8)
                                        .fill(
                                            selected
                                                ? Color(nsColor: palette.accentColor).opacity(0.12)
                                                : Color(nsColor: .controlBackgroundColor).opacity(0.55)
                                        )
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8)
                                        .stroke(
                                            selected
                                                ? Color(nsColor: palette.accentColor)
                                                : Color(nsColor: .separatorColor).opacity(0.45),
                                            lineWidth: selected ? 1.5 : 0.75
                                        )
                                )
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    // Live miniature preview of the selected candidate bar palette.
                    let activePalette = CandidateThemePalette.resolve(config.candidate_theme)
                    let previewFont = CGFloat(min(22, max(13, config.candidate_font_size)))
                    let previewItems = ["清风", "轻风", "清丰", "青峰", "晴风"]
                    HStack(spacing: 6) {
                        ForEach(Array(previewItems.enumerated()), id: \.offset) { idx, word in
                            HStack(spacing: 3) {
                                Text("\(idx + 1).")
                                    .font(.system(size: max(11, round(previewFont * 0.82)), weight: .medium, design: .monospaced))
                                    .foregroundStyle(Color(nsColor: idx == 0 ? activePalette.selectedIndexText : activePalette.secondaryText))
                                Text(word)
                                    .font(.system(size: previewFont, weight: idx == 0 ? .semibold : .regular))
                                    .foregroundStyle(Color(nsColor: idx == 0 ? activePalette.selectedPrimaryText : activePalette.primaryText))
                            }
                            .padding(.horizontal, 7)
                            .padding(.vertical, 4)
                            .background(
                                RoundedRectangle(cornerRadius: 6)
                                    .fill(Color(nsColor: idx == 0 ? activePalette.selectedBackground : activePalette.normalBackground))
                            )
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(
                        RoundedRectangle(cornerRadius: 10)
                            .fill(
                                (activePalette == .system || activePalette == .appleNative)
                                    ? Color(nsColor: .windowBackgroundColor).opacity(0.92)
                                    : Color(nsColor: activePalette.panelTint)
                            )
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(Color(nsColor: activePalette.borderColor), lineWidth: 0.75)
                    )
                    .shadow(color: .black.opacity(0.06), radius: 4, y: 1)
                    .padding(.top, 2)
                }

                Picker("候选栏排列方向", selection: $config.candidate_layout) {
                    Text("横排单行（按下键 ↓ 可展开 5×5 面板）").tag("horizontal")
                    Text("竖排列表").tag("vertical")
                }
                Stepper("每页候选词数量：\(config.page_size) 个", value: $config.page_size, in: 3...9)
                HStack(spacing: 12) {
                    Picker("候选词字号预设", selection: $config.candidate_font_size) {
                        Text("紧凑 (14 pt)").tag(14)
                        Text("标准 (15 pt，默认)").tag(15)
                        Text("舒适 (17 pt)").tag(17)
                        Text("大号 (19 pt)").tag(19)
                        Text("特大 (22 pt)").tag(22)
                        Text("超大 (24 pt)").tag(24)
                        Text("巨幕 (28 pt)").tag(28)
                    }
                    Stepper("\(config.candidate_font_size) pt", value: $config.candidate_font_size, in: 13...28)
                        .fixedSize()
                }
            }
        }
        .formStyle(.grouped)
    }

    private var fuzzyPinyinTab: some View {
        Form {
            Section("常用拼写兼容（默认开启）") {
                Toggle("ue ↔ ve（略 lue/lve、虐 nue/nve）", isOn: $config.fuzzy.ue_ve)
            }

            Section("快捷预设（新安装默认全部关闭）") {
                HStack(spacing: 12) {
                    Button("开启全部常用模糊音") {
                        config.fuzzy.z_zh = true
                        config.fuzzy.c_ch = true
                        config.fuzzy.s_sh = true
                        config.fuzzy.an_ang = true
                        config.fuzzy.en_eng = true
                        config.fuzzy.in_ing = true
                        config.fuzzy.ian_iang = true
                        config.fuzzy.uan_uang = true
                    }
                    Button("全部关闭（严格标准音）") {
                        config.fuzzy.z_zh = false
                        config.fuzzy.c_ch = false
                        config.fuzzy.s_sh = false
                        config.fuzzy.n_l = false
                        config.fuzzy.f_h = false
                        config.fuzzy.r_l = false
                        config.fuzzy.an_ang = false
                        config.fuzzy.en_eng = false
                        config.fuzzy.in_ing = false
                        config.fuzzy.ian_iang = false
                        config.fuzzy.uan_uang = false
                    }
                    Spacer()
                }
            }

            Section("声母与韵母模糊对（零词库膨胀实时代数展开）") {
                Grid(alignment: .leading, horizontalSpacing: 24, verticalSpacing: 10) {
                    GridRow {
                        Toggle("z ↔ zh（平翘舌）", isOn: $config.fuzzy.z_zh)
                        Toggle("c ↔ ch（平翘舌）", isOn: $config.fuzzy.c_ch)
                        Toggle("s ↔ sh（平翘舌）", isOn: $config.fuzzy.s_sh)
                    }
                    GridRow {
                        Toggle("an ↔ ang（前后鼻音）", isOn: $config.fuzzy.an_ang)
                        Toggle("en ↔ eng（前后鼻音）", isOn: $config.fuzzy.en_eng)
                        Toggle("in ↔ ing（前后鼻音）", isOn: $config.fuzzy.in_ing)
                    }
                    GridRow {
                        Toggle("ian ↔ iang", isOn: $config.fuzzy.ian_iang)
                        Toggle("uan ↔ uang", isOn: $config.fuzzy.uan_uang)
                        Toggle("n ↔ l（鼻边音）", isOn: $config.fuzzy.n_l)
                    }
                    GridRow {
                        Toggle("f ↔ h", isOn: $config.fuzzy.f_h)
                        Toggle("r ↔ l", isOn: $config.fuzzy.r_l)
                        Spacer()
                    }
                }
            }
        }
        .formStyle(.grouped)
    }

    private var lexiconAndModelTab: some View {
        Form {
            Section("端侧引擎与神经网络状态") {
                if let status {
                    LabeledContent("已挂载词条总数", value: "\(status.word_entries)")
                    LabeledContent("拼音索引组数", value: "\(status.pinyin_keys)")
                    LabeledContent("已挂载扩展卡带 (.imepack)", value: "\(status.installed_packs ?? 0) 个")
                    LabeledContent("已学习个人习惯词条", value: "\(status.learned_habits) 条")
                    LabeledContent(
                        "端侧神经解码引擎",
                        value: status.neural_loaded
                            ? "Qwen3 BI-12L 原生 Metal 3.1 已就绪（v\(updater.installedBaseModelVersion ?? "0.17.1") · 激活 \(status.active_loras ?? 0) 个 LoRA）"
                            : "统计双轨模式"
                    )
                    if let baseUpd = updater.availableBaseModelUpdate {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("发现新版基础神经模型 v\(baseUpd.effectiveBaseModelVersion)（独立热更新，无需重装应用）")
                                    .font(.caption)
                                    .foregroundStyle(.orange)
                                Spacer()
                                if updater.isUpdatingBaseModel {
                                    if updater.downloadFraction == nil {
                                        ProgressView().controlSize(.small)
                                    }
                                } else {
                                    Button("热更新基础模型") {
                                        updater.installOrUpdateBaseModel {
                                            self.status = ChimeEngineBridge.shared.getStatus()
                                        }
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .controlSize(.small)
                                }
                            }
                            if updater.isUpdatingBaseModel {
                                if let frac = updater.downloadFraction {
                                    ProgressView(value: frac)
                                        .progressViewStyle(.linear)
                                }
                                if !updater.statusMessage.isEmpty {
                                    Text(updater.statusMessage)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                    LabeledContent(
                        "高精度重排器 (Two-Tier)",
                        value: (status.tier2_loaded ?? false)
                            ? "已挂载本地 4-bit MLX 重排器"
                            : (config.tier2_enabled ? "已开启（等待有效模型目录）" : "未启用")
                    )
                }
            }

            Section("高精度本地两阶段重排（Two-Tier · 可选 · 100% 离线）") {
                Toggle(
                    "启用置信度门控 Two-Tier 本地重排（低置信度长句自动精排）",
                    isOn: $config.tier2_enabled
                )

                LabeledContent("本地模型目录") {
                    Text(
                        config.tier2_model_dir.isEmpty
                            ? ((status?.tier2_model_dir?.isEmpty == false)
                                ? (status?.tier2_model_dir ?? "")
                                : "默认：~/Library/Application Support/Chime/models/tier2")
                            : config.tier2_model_dir
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                }

                HStack(spacing: 10) {
                    Button("选择本地模型目录…") {
                        if let chosen = ChimeSettingsWindowController.shared.presentTier2ModelFolderPanel() {
                            config.tier2_model_dir = chosen
                            config.tier2_enabled = true
                        }
                    }
                    if !config.tier2_model_dir.isEmpty {
                        Button("恢复默认目录") {
                            config.tier2_model_dir = ""
                        }
                    }
                    Spacer()
                }

                Picker("置信度触发阈值 (margin)", selection: $config.tier2_margin_threshold) {
                    Text("保守 (1.5 · 仅极低置信度)").tag(1.5)
                    Text("精准 (2.2 · 推荐)").tag(2.2)
                    Text("平衡 (3.0)").tag(3.0)
                    Text("积极 (4.5 · 更多长句精排)").tag(4.5)
                }

                Picker("Tier-2 语义融合权重 (alpha)", selection: $config.tier2_alpha) {
                    Text("温和 (0.35)").tag(0.35)
                    Text("黄金配比 (0.45 · 推荐)").tag(0.45)
                    Text("均衡 (0.65)").tag(0.65)
                    Text("偏重 Tier-2 (0.85)").tag(0.85)
                }

                Text("推荐使用 14B 蒸馏 BI-16L 4-bit (~481 MB，盲测 94.36%，p50 零额外开销)；也兼容 Qwen3-1.7B/4B-Base 4-bit。仅在 Tier-1 前两名分差低于阈值时触发，5 分钟空闲自动卸载释放内存。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("神经灰字 Tab 联想与智能标点（离线 Metal · 异步零阻塞）") {
                Toggle("EAGLE-1L 神经灰字 Tab 续写（~8 MB · 1.5 ms）", isOn: $config.neural_ghost_tab)
                Toggle("智能标点 Tab 提示（？/！/。/，· ~1 MB · <0.2 ms）", isOn: $config.smart_punct_ghost)
                Text("上屏后在后台异步预测高置信度后续词组或句末标点，仅在置信度达标时于候选栏右侧以「⇥ 联想」灰字提示，按 Tab 即可一键上屏，继续打字自动消失。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("官方扩展卡带一键安装与更新（SHA-256 校验 · 热挂载免重启）") {
                ForEach(OfficialPackCatalogItem.catalog) { item in
                    let installed = status?.pack_details?.first(where: { $0.id == item.id })
                    let remoteVer = updater.latestManifest?.effectivePacksVersion
                    let hasPackUpdate = if let inst = installed, let rVer = remoteVer {
                        ChimeUpdateManager.isVersionNewer(rVer, than: inst.version)
                    } else {
                        false
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        HStack(alignment: .center, spacing: 8) {
                            Text(item.title)
                                .fontWeight(.semibold)
                            Text(item.routingBadge)
                                .font(.caption2)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.accentColor.opacity(0.12))
                                .clipShape(Capsule())
                            Spacer()
                            if updater.activePackDownloadId == item.id {
                                ProgressView()
                                    .controlSize(.small)
                                Text("下载中…")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            } else if let inst = installed {
                                if hasPackUpdate, let rVer = remoteVer {
                                    Button("更新至 v\(rVer)") {
                                        updater.installOrUpdateOfficialPack(packId: item.id) {
                                            status = ChimeEngineBridge.shared.getStatus()
                                        }
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .controlSize(.small)
                                } else {
                                    Text("已挂载 v\(inst.version)")
                                        .font(.caption)
                                        .foregroundStyle(.green)
                                }
                                Button("卸载") {
                                    _ = ChimeEngineBridge.shared.removePack(id: item.id)
                                    status = ChimeEngineBridge.shared.getStatus()
                                }
                                .controlSize(.small)
                            } else {
                                Button("一键安装 (\(item.approxSize))") {
                                    updater.installOrUpdateOfficialPack(packId: item.id) {
                                        status = ChimeEngineBridge.shared.getStatus()
                                    }
                                }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.small)
                            }
                        }
                        Text(item.summary)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 3)
                }
                if !updater.statusMessage.isEmpty {
                    Text(updater.statusMessage)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Section("本地词库导入与个人数据管理") {
                Toggle("记录本地打字训练样本（仅存本机 SQLite，供导出 Colab 微调个人 LoRA）", isOn: $config.record_training_samples)

                HStack(spacing: 10) {
                    Button("导入词库或 .imepack…") {
                        ChimeSettingsWindowController.shared.presentImportOpenPanel()
                        status = ChimeEngineBridge.shared.getStatus()
                    }
                    Button("热重载配置与模型") {
                        ChimeEngineBridge.shared.reloadAssets()
                        if let fresh = ChimeEngineBridge.shared.getConfig() {
                            config = fresh
                        }
                        status = ChimeEngineBridge.shared.getStatus()
                    }
                    Spacer()
                    Button("清空个人习惯词频…", role: .destructive) {
                        confirmClearHabits = true
                    }
                }

                Divider()

                HStack(spacing: 10) {
                    Button("导出个人词库 (.chimesync · AirDrop 到 iPhone)…") {
                        presentUserSyncExportPanel()
                    }
                    Button("导入 .chimesync 词库…") {
                        presentUserSyncImportPanel()
                    }
                    Spacer()
                }
                if let syncMsg = syncStatusMessage {
                    Text(syncMsg)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Divider()

                Toggle("iCloud 私有词库自动同步（Mac ↔ iPhone，默认关闭）", isOn: $cloudSync.isEnabled)
                HStack(spacing: 10) {
                    Text(cloudSync.statusMessage)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    if cloudSync.isEnabled {
                        Button(cloudSync.isSyncing ? "同步中…" : "立即同步") {
                            Task { await cloudSync.syncNow() }
                        }
                        .disabled(cloudSync.isSyncing)
                    }
                }
            }
        }
        .formStyle(.grouped)
    }

    private var voiceEnabledBinding: Binding<Bool> {
        Binding(
            get: { config.voice.enabled },
            set: { newValue in
                config.voice.enabled = newValue
                voiceModels.refresh()
                if newValue {
                    micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
                } else {
                    ChimeVoiceController.shared.shutdownWorker()
                    if voiceModels.diskUsageBytes > 0 {
                        confirmCleanVoiceOnDisable = true
                    }
                }
            }
        )
    }

    private var micStatusText: String {
        switch micStatus {
        case .authorized: "已允许 Chime 使用麦克风"
        case .notDetermined: "尚未授权（开启后首次按住快捷键时系统会询问）"
        case .denied, .restricted: "已拒绝：请在系统设置中允许 Chime 使用麦克风"
        @unknown default: "未知"
        }
    }

    private var voiceInputTab: some View {
        Form {
            Section("按住说话（100% 本地 MLX 离线推理，默认关闭）") {
                Toggle("启用离线语音输入", isOn: voiceEnabledBinding)

                if config.voice.enabled && !voiceModels.installed && voiceModels.progressMessage == nil {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("尚未下载离线语音模型：下载 \(VoiceModelPack.defaultDisplayName)（\(VoiceModelPack.approxDownloadSizeText)）后即可离线按住说话。")
                            .font(.caption)
                            .foregroundStyle(.orange)
                        HStack(spacing: 10) {
                            Button("立即下载离线模型（\(VoiceModelPack.approxDownloadSizeText)）") {
                                voiceModels.downloadOfficialPack()
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                            Button("从本地目录导入…") {
                                presentVoiceModelImportPanel()
                            }
                            .controlSize(.small)
                        }
                    }
                    .padding(.vertical, 4)
                }

                Picker("按住快捷键", selection: $config.voice.hotkey) {
                    Text("右 Option ⌥（推荐）").tag("right_option")
                    Text("左 Option ⌥").tag("left_option")
                    Text("任意 Option ⌥（左 / 右）").tag("any_option")
                    Text("右 Command ⌘").tag("right_command")
                    Text("右 Control ⌃").tag("right_control")
                    Text("Fn / 🌐").tag("fn")
                }

                Picker("输出风格", selection: $config.voice.output_style) {
                    Text("原始转写（原样保留口语与语气词）").tag("raw")
                    Text("轻度清洗（推荐 · 去语气词/修标点/数字 ITN）").tag("light_clean")
                    Text("书面润色（更精简 + BI-12L 语义过滤口头禅）").tag("written_polish")
                }

                if config.voice.output_style != "raw" {
                    TextField(
                        "自定义过滤口头禅",
                        text: $config.voice.custom_fillers,
                        prompt: Text("可选，逗号分隔，如：那个, 就是说, 然后呢")
                    )
                    Text("仅在非引号内生效（例如说出「我说的词儿是“那个”」不会被误删）。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Toggle("边说边流式出字（录音时实时预览，松键输出完整标点稿）", isOn: $config.voice.live_preview)
                Toggle("个人词库与语境偏置（注入本地常用实体与近期上下文，提升专名识别）", isOn: $config.voice.context_biasing)
                Toggle("无焦点输入框时仍允许语音输入并自动复制到剪贴板（适合远程桌面 / 串流 / 画布应用）", isOn: $config.voice.allow_clipboard_fallback)
                Toggle("Debug 飞行记录模式（本地留存最近 200 条 WAV 与转写全链路日志，用于打分与微调）", isOn: $config.voice.debug_mode)

                Toggle("空闲时自动释放模型内存（关闭则常驻内存，随时按下零冷启动延迟）", isOn: $config.voice.auto_unload_idle)

                if config.voice.auto_unload_idle {
                    Picker("空闲多久后释放", selection: $config.voice.idle_unload_minutes) {
                        Text("2 分钟").tag(UInt64(2))
                        Text("5 分钟（推荐）").tag(UInt64(5))
                        Text("10 分钟").tag(UInt64(10))
                        Text("15 分钟").tag(UInt64(15))
                        Text("30 分钟").tag(UInt64(30))
                        Text("60 分钟").tag(UInt64(60))
                    }
                }

                HStack(spacing: 10) {
                    Button("立即释放模型内存") {
                        ChimeVoiceController.shared.releaseLoadedModelsNow()
                        memoryReleaseNotice = "已释放语音与改写模型内存，下次使用时将自动重新加载。"
                    }
                    .controlSize(.small)

                    if let memoryReleaseNotice {
                        Text(memoryReleaseNotice)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                Text(
                    config.voice.auto_unload_idle
                        ? "按住 \(ChimeVoiceController.hotkeyLabel(config.voice.hotkey)) 即可开始说话（按下即预录防吞首字），松开后一次性上屏，按 Esc 取消。密码框自动熔断不录音；空闲 \(config.voice.idle_unload_minutes) 分钟后自动退出推理子进程并释放统一内存，下次冷加载时 HUD 会提示正在加载。"
                        : "按住 \(ChimeVoiceController.hotkeyLabel(config.voice.hotkey)) 即可开始说话（按下即预录防吞首字），松开后一次性上屏，按 Esc 取消。密码框自动熔断不录音；当前已开启模型常驻模式（仅首次冷加载或系统睡眠后需重新加载）。"
                )
                    .font(.caption)
                    .foregroundStyle(.secondary)

                if config.voice.hotkey == "fn" {
                    Text("使用 Fn 前，请在「系统设置 › 键盘」中把「按下 🌐 键时」设为「不执行任何操作」，避免与系统听写冲突。")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }

            Section("本地语音模型（按需下载，关闭时可一键彻底清理）") {
                Picker("语音模型档位", selection: $selectedVoiceTier) {
                    ForEach(VoiceModelTier.allCases) { tier in
                        Text(tier.title).tag(tier)
                    }
                }
                .disabled(voiceModels.progressMessage != nil)

                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(selectedVoiceTier == .pro
                             ? "Chime Voice Pro 1.7B (MLX a4e8d4 · FLEURS 3.76% · ASCEND 中英混说 6.05%)"
                             : "Qwen3-ASR-0.6B Wave 15 (MLX a4e8d4 · 轻量极速 · ASCEND 中英混说 8.29%)")
                            .font(.body)
                        Text("独立复用 Chime 内置 MLX Metal 引擎 · 原生标点 / 数字 ITN / 中英混说 · 音频零上传、零落盘")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }

                if let progress = voiceModels.progressMessage {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 10) {
                            if voiceModels.downloadFraction == nil {
                                ProgressView().controlSize(.small)
                            }
                            Text(progress)
                                .font(.caption)
                            Spacer()
                            Button("取消下载") {
                                voiceModels.cancelDownload()
                            }
                            .controlSize(.small)
                        }
                        if let frac = voiceModels.downloadFraction {
                            ProgressView(value: frac)
                                .progressViewStyle(.linear)
                        }
                    }
                } else {
                    HStack(spacing: 10) {
                        if voiceModels.installed {
                            let nextVoiceVer = voiceModels.availableUpdateVersion(manifest: updater.latestManifest)
                            let tierMatches = voiceModels.installedTier == selectedVoiceTier
                            let statusSuffix = (nextVoiceVer == nil && tierMatches) ? " · 已是最新" : ""
                            Text("已安装 \(voiceModels.installedTier.shortName)（v\(voiceModels.installedVersion ?? "0.19.0")\(statusSuffix) · 占用 \(voiceModels.formattedDiskUsage)）")
                                .foregroundStyle(.green)
                            Spacer()
                            if !tierMatches {
                                Button("切换并下载 \(selectedVoiceTier.shortName)（\(selectedVoiceTier.approxSizeText)）") {
                                    voiceModels.downloadOfficialPack(tier: selectedVoiceTier)
                                }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.small)
                            } else if let nextVoiceVer {
                                Button("热更新至 v\(nextVoiceVer)") {
                                    voiceModels.downloadOfficialPack(tier: selectedVoiceTier)
                                }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.small)
                            }
                            Button("清理模型…", role: .destructive) {
                                confirmRemoveVoiceModel = true
                            }
                            .controlSize(.small)
                        } else {
                            let targetVoiceVer = updater.latestManifest?.effectiveVoiceModelVersion ?? "0.22.0"
                            Text("未安装（本地占用 \(voiceModels.formattedDiskUsage)）")
                                .foregroundStyle(.secondary)
                            Spacer()
                            Button("从本地目录导入…") {
                                presentVoiceModelImportPanel()
                            }
                            .controlSize(.small)
                            Button("下载 \(selectedVoiceTier.shortName) v\(targetVoiceVer)（\(selectedVoiceTier.approxSizeText)）") {
                                voiceModels.downloadOfficialPack(tier: selectedVoiceTier)
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        }
                    }
                }

                Text("语音模型与 Chime 主程序独立版本化；主程序升级时若模型无变化，无需重新下载。")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                if voiceModels.installed && voiceModels.progressMessage == nil {
                    let nextTaggerVer = voiceModels.availableEditTaggerUpdate(manifest: updater.latestManifest)
                    HStack(spacing: 10) {
                        if voiceModels.editTaggerInstalled {
                            let taggerSuffix = nextTaggerVer == nil ? " · 4 ms 零幻觉 Pass 2" : ""
                            Text("双向润色引擎：已安装（v\(voiceModels.editTaggerVersion ?? "0.25.0")\(taggerSuffix)）")
                                .font(.caption)
                                .foregroundStyle(.green)
                        } else {
                            Text("双向润色引擎：未安装（安装后 Pass 2 提速 30× 且杜绝幻觉截断）")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if let nextTaggerVer {
                            Button(voiceModels.editTaggerInstalled ? "更新润色引擎 v\(nextTaggerVer)" : "下载双向润色引擎（约 70 MB）") {
                                voiceModels.downloadOfficialEditTagger()
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        }
                    }

                    HStack(spacing: 10) {
                        if voiceModels.personalAdapterInstalled {
                            let sizeStr = VoiceModelPack.formatByteCount(voiceModels.personalAdapterBytes)
                            Text(
                                voiceModels.personalAdapterEnabled
                                    ? "个人声学 LoRA：已挂载（99_personal，\(sizeStr)，冻结底座零遗忘）"
                                    : "个人声学 LoRA：已停用（\(sizeStr)，可随时重新挂载）"
                            )
                            .font(.caption)
                            .foregroundStyle(voiceModels.personalAdapterEnabled ? .green : .secondary)
                        } else if voiceModels.activeExternalAdapterCount > 0 {
                            Text("外部语音适配卡：已挂载 \(voiceModels.activeExternalAdapterCount) 个（冻结底座热插拔）")
                                .font(.caption)
                                .foregroundStyle(.green)
                        } else {
                            Text(
                                voiceModels.localVoiceSampleCount > 0
                                    ? "个人声学 / 方言 LoRA：未挂载（本机已沉淀 \(voiceModels.localVoiceSampleCount) 条录音样本；跨模态 1 次纠错已即时生效）"
                                    : "个人声学 / 方言 LoRA：未挂载（跨模态 1 次纠错已即时生效；支持热插拔 adapters/*.safetensors）"
                            )
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if voiceModels.personalAdapterInstalled {
                            Button(voiceModels.personalAdapterEnabled ? "停用" : "启用") {
                                voiceModels.togglePersonalAdapter()
                            }
                            .controlSize(.small)
                            Button("移除", role: .destructive) {
                                voiceModels.removePersonalAdapter()
                            }
                            .controlSize(.small)
                        }
                        Button("导入适配卡…") {
                            voiceModels.importExternalAdapter()
                        }
                        .controlSize(.small)
                        Button("适配卡目录") {
                            voiceModels.openAdaptersFolder()
                        }
                        .controlSize(.small)
                    }
                }

                if let err = voiceModels.errorMessage {
                    Text(err)
                        .font(.caption)
                        .foregroundStyle(.red)
                }
            }

            Section("麦克风权限与录音上限") {
                HStack {
                    Text(micStatusText)
                    Spacer()
                    if micStatus == .notDetermined {
                        Button("请求权限") {
                            Task {
                                _ = await AVCaptureDevice.requestAccess(for: .audio)
                                micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
                            }
                        }
                    } else if micStatus != .authorized {
                        Button("打开系统设置") {
                            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
                                NSWorkspace.shared.open(url)
                            }
                        }
                    }
                }

                Stepper(
                    "单次最长录音：\(config.voice.max_record_secs) 秒（约 \(max(1, config.voice.max_record_secs / 60)) 分钟，长录音自动分段实时上屏）",
                    value: $config.voice.max_record_secs,
                    in: 10...1800,
                    step: 30
                )
                Section("离线选区语音改写（Qwen3-Instruct MLX）") {
                    if let pack = rewriteManager.installedPack() {
                        HStack {
                            Label("已安装：\(pack.displayName)", systemImage: "sparkles")
                            Spacer()
                            Button("卸载模型", role: .destructive) {
                                try? rewriteManager.deleteInstalledPack(pack.id)
                            }
                        }
                    } else {
                        Text("未安装改写模型（默认不随主包捆绑；导入本地 Qwen3-1.7B / 4B MLX 4-bit 目录即可启用 100% 离线选区改写）。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    HStack(spacing: 10) {
                        Button("导入本地 Qwen3 改写模型目录…") {
                            presentRewriteModelImportPanel()
                        }
                        Spacer()
                    }
                    Text("用法：选中文本后按住 Shift + 语音热键（或录音中按 Tab）口述指令，在悬浮窗内按 Enter 原子替换（支持单步 Cmd+Z）、Tab 语音追问、R 原话直出、Esc 取消。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
        .alert("已关闭语音输入，是否清理本地语音模型？", isPresented: $confirmCleanVoiceOnDisable) {
            Button("清理模型（释放 \(voiceModels.formattedDiskUsage)）", role: .destructive) {
                voiceModels.removeAllModels()
            }
            Button("保留模型（仅停用）", role: .cancel) {}
        } message: {
            Text("清理将删除 ~/Library/Application Support/Chime/voice-models 下的全部语音模型文件并回收全部空间，之后可随时重新下载。")
        }
        .confirmationDialog("清理本地离线语音模型？", isPresented: $confirmRemoveVoiceModel) {
            Button("彻底清理（释放 \(voiceModels.formattedDiskUsage)）", role: .destructive) {
                voiceModels.removeAllModels()
            }
        } message: {
            Text("仅删除按需下载的语音权重，不影响拼音输入、词库或个人习惯。以后可随时重新下载。")
        }
    }

    private func presentRewriteModelImportPanel() {
        let panel = NSOpenPanel()
        panel.title = "选择本地 MLX 4-bit Qwen3-Instruct 改写模型目录（含 config.json / safetensors / tokenizer）"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            try? rewriteManager.importPackFromLocalDirectory(url, packId: RewriteManager.availablePacks[0].id)
        }
    }

    private func presentVoiceModelImportPanel() {
        let panel = NSOpenPanel()
        panel.title = "选择本地离线语音模型目录（含 model.safetensors / voice_config.json / vocab.json / merges.txt）"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            voiceModels.importFromLocalDirectory(url)
            selectedVoiceTier = voiceModels.installedTier
        }
    }

    private func presentUserSyncExportPanel() {
        guard let data = ChimeEngineBridge.shared.exportUserSyncData() else {
            syncStatusMessage = "导出失败：引擎尚未就绪。"
            return
        }
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd"
        let panel = NSSavePanel()
        panel.title = "导出个人词库同步包（右键可用 AirDrop 发送至 iPhone）"
        panel.nameFieldStringValue = "Chime-Mac-词库-\(formatter.string(from: Date())).chimesync"
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try data.write(to: url, options: .atomic)
                syncStatusMessage = "已导出个人词库（\(String(format: "%.1f KB", Double(data.count) / 1024.0))），可直接 AirDrop 至 iPhone。"
                NSWorkspace.shared.activateFileViewerSelecting([url])
            } catch {
                syncStatusMessage = "导出失败：\(error.localizedDescription)"
            }
        }
    }

    private func presentUserSyncImportPanel() {
        let panel = NSOpenPanel()
        panel.title = "选择 .chimesync 个人词库同步包进行无损增量合并"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            do {
                let data = try Data(contentsOf: url)
                if let report = ChimeEngineBridge.shared.importUserSyncData(data) {
                    status = ChimeEngineBridge.shared.getStatus()
                    syncStatusMessage = "同步完成：已合并 \(report.habits_merged) 条个人词、\(report.bigrams_merged) 条连词（当前累计 \(report.total_habits) 条）。"
                } else {
                    syncStatusMessage = "导入失败：文件不是有效的 .chimesync 同步包。"
                }
            } catch {
                syncStatusMessage = "读取同步文件失败：\(error.localizedDescription)"
            }
        }
    }
}
