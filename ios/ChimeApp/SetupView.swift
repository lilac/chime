import SwiftUI
import UIKit

/// Clean consumer Home screen (`v2`):
/// - Collapses setup instructions automatically once Chime Keyboard is enabled.
/// - Surfaces a crisp 3-pill readiness strip (Keyboard · Offline Voice · Mac Sync).
/// - Puts an inviting offline Voice & Typing Scratchpad front and center.
struct SetupView: View {
    @Binding var scratchpadText: String
    let settings: ChimeSharedSettings
    let modelStore: VoiceModelStore
    let onOpenDictation: () -> Void

    @State private var isKeyboardEnabled: Bool = false
    @State private var copiedFeedback: Bool = false
    @State private var cloudSync = CloudSyncManager.shared

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    if !isKeyboardEnabled {
                        onboardingCard
                    } else {
                        readinessStrip
                    }

                    noteStudioCard

                    quickTipsCard
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)
                .padding(.bottom, 24)
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle("Chime")
            .onAppear {
                refreshKeyboardEnabledStatus()
            }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didBecomeActiveNotification)) { _ in
                refreshKeyboardEnabledStatus()
            }
        }
    }

    // MARK: - Adaptive Onboarding (Shown Only Until Enabled)

    private var onboardingCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 12) {
                Image(systemName: "keyboard.fill")
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(width: 44, height: 44)
                    .background(
                        LinearGradient(
                            colors: [.blue, .indigo],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ),
                        in: RoundedRectangle(cornerRadius: 12, style: .continuous)
                    )

                VStack(alignment: .leading, spacing: 2) {
                    Text("两步启用 Chime 键盘")
                        .font(.headline)
                    Text("100% 本地离线 · 隐私绝不上传")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            VStack(alignment: .leading, spacing: 10) {
                OnboardingStepLine(index: "1", text: "打开系统「设置 → 键盘 → 键盘」，添加「Chime」")
                OnboardingStepLine(index: "2", text: "开启「允许完全访问」，解锁微信内离线语音与 Mac 词库同步")
            }

            Button {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(url)
                }
            } label: {
                HStack {
                    Image(systemName: "gear")
                    Text("前往系统设置")
                        .fontWeight(.semibold)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
            }
            .buttonStyle(.borderedProminent)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Compact Readiness Strip (Once Keyboard Is Enabled)

    private var readinessStrip: some View {
        HStack(spacing: 8) {
            StatusChip(
                icon: "checkmark.circle.fill",
                title: "键盘就绪",
                tint: .green
            )
            StatusChip(
                icon: "waveform",
                title: settings.voiceEngineMode == .qwen3Pro && modelStore.isModelReady ? "双语语音" : "极速语音",
                tint: settings.voiceEnabled ? .blue : .secondary
            )
            StatusChip(
                icon: "icloud.fill",
                title: cloudSync.isEnabled ? "Mac 已同步" : "本地词库",
                tint: cloudSync.isEnabled ? .indigo : .secondary
            )
        }
        .frame(maxWidth: .infinity)
    }

    // MARK: - Instant Voice & Typing Scratchpad

    private var noteStudioCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("速记与试打")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if !scratchpadText.isEmpty {
                    Button {
                        UIPasteboard.general.string = scratchpadText
                        copiedFeedback = true
                        UINotificationFeedbackGenerator().notificationOccurred(.success)
                        Task {
                            try? await Task.sleep(for: .seconds(1.4))
                            copiedFeedback = false
                        }
                    } label: {
                        Label(copiedFeedback ? "已复制" : "复制", systemImage: copiedFeedback ? "checkmark" : "doc.on.doc")
                            .font(.caption.weight(.medium))
                    }
                    .buttonStyle(.borderless)

                    Button("清空", role: .destructive) {
                        scratchpadText = ""
                    }
                    .font(.caption.weight(.medium))
                    .buttonStyle(.borderless)
                    .padding(.leading, 8)
                }
            }

            ZStack(alignment: .topLeading) {
                if scratchpadText.isEmpty {
                    Text("点这里切到 Chime 键盘试试手感，或直接点下方语音速记…")
                        .font(.body)
                        .foregroundStyle(.tertiary)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 8)
                        .allowsHitTesting(false)
                }

                TextEditor(text: $scratchpadText)
                    .font(.body)
                    .frame(minHeight: 150)
                    .scrollContentBackground(.hidden)
            }

            Button {
                onOpenDictation()
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "waveform")
                        .font(.system(size: 16, weight: .semibold))
                    Text("开始离线语音速记")
                        .font(.subheadline.weight(.semibold))
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
            }
            .buttonStyle(.borderedProminent)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Compact Gesture Tips

    private var quickTipsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("顺手小技巧")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.secondary)

            TipLine(icon: "arrow.up.square", text: "顶排字母 q–p 向上轻滑，直接输入数字 1–0")
            TipLine(icon: "space", text: "长按空格左右滑动移动光标；闲置双击空格智能断句")
            TipLine(icon: "waveform.circle", text: "微信中点键盘候选栏右侧「语音」，免切换原地说话")
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private func refreshKeyboardEnabledStatus() {
        let modes = UITextInputMode.activeInputModes
        isKeyboardEnabled = modes.contains { mode in
            let id = (mode.value(forKey: "identifier") as? String) ?? ""
            return id.contains("app.tyrchen.chime")
        }
    }
}

private struct OnboardingStepLine: View {
    let index: String
    let text: String

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Text(index)
                .font(.caption.weight(.bold))
                .foregroundStyle(.white)
                .frame(width: 20, height: 20)
                .background(Color.blue, in: Circle())
            Text(text)
                .font(.subheadline)
                .foregroundStyle(.primary)
        }
    }
}

private struct StatusChip: View {
    let icon: String
    let title: String
    let tint: Color

    var body: some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.caption.weight(.semibold))
                .foregroundStyle(tint)
            Text(title)
                .font(.caption.weight(.medium))
                .foregroundStyle(.primary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 9)
        .padding(.horizontal, 8)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    }
}

private struct TipLine: View {
    let icon: String
    let text: String

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            Image(systemName: icon)
                .font(.subheadline)
                .foregroundStyle(.blue)
                .frame(width: 22)
            Text(text)
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }
}
