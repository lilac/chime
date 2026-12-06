import AppKit
import ApplicationServices
import Carbon
import Foundation

/// Privacy-first, non-blocking macOS live context sampler for the cross-modal entity bus.
///
/// Extracts ONLY lightweight, zero-prompt hints (frontmost app name via local `NSWorkspace`, plus
/// focused window title via off-main-thread AX with an 80 ms timeout ONLY when the user has
/// already granted `AXIsProcessTrusted()`). Never reads the system clipboard in the background and
/// never triggers macOS TCC Accessibility or Pasteboard permission prompts.
///
/// Crucially, AX IPC NEVER runs synchronously on the IMK main thread inside `activateServer` —
/// calling `AXUIElementCopyAttributeValue` back into the client app (e.g. Ghostty) while the
/// client is blocked waiting for `activateServer` XPC causes a synchronous re-entrant IPC stall on
/// every tab switch!
@MainActor
public final class LiveContextExtractor {
    public static let shared = LiveContextExtractor()

    private static let axQueue = DispatchQueue(
        label: "app.tyrchen.inputmethod.Chime.liveContextAX",
        qos: .utility
    )

    private var lastSampleAt: TimeInterval = 0
    private var lastWindowTitle: String = ""
    private var lastFocusedSnapshotHash: Int = 0
    private var lastAppName: String = ""
    private var axInFlight: Bool = false
    private var pendingActivateWork: DispatchWorkItem?

    private init() {}

    /// Schedules a coalesced, non-blocking context sample after focus/tab transitions (`80 ms`
    /// debounce) so rapid tab switching in terminals/IDEs pays zero main-thread IPC cost.
    public func scheduleAfterActivation(
        secureInput: Bool,
        sink: @escaping @MainActor (String) -> Void
    ) {
        pendingActivateWork?.cancel()
        guard !secureInput else { return }
        let work = DispatchWorkItem { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, !IsSecureEventInputEnabled() else { return }
                self.sampleAndIngest(secureInput: false, force: true, sink: sink)
            }
        }
        pendingActivateWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(80), execute: work)
    }

    /// Samples focused app name (local `NSWorkspace`) and, if Accessibility is already trusted,
    /// focused window title strictly asynchronously off the main thread (throttled to `2.0 s`
    /// unless `force == true`, and strictly bypassed whenever `secureInput == true`).
    public func sampleAndIngest(
        secureInput: Bool,
        force: Bool = false,
        sink: @escaping @MainActor (String) -> Void
    ) {
        guard !secureInput else { return }

        let now = ProcessInfo.processInfo.systemUptime
        let shouldSampleAX = !axInFlight && (force || (now - lastSampleAt >= 2.0))

        // Sample focused window title and focused text off the main thread (80 ms timeout ONLY
        // when `AXIsProcessTrusted()` is already true). Never feed the frontmost app's own chrome
        // name (`Ghostty`, `Terminal`, `Safari`, ...) as a document entity — it wastes Pass 1
        // context slots without carrying real user content.
        if shouldSampleAX, let frontApp = NSWorkspace.shared.frontmostApplication {
            lastSampleAt = now
            let appName = frontApp.localizedName?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if !appName.isEmpty {
                lastAppName = appName
            }
            // Only issue AX window-title IPC if the user has ALREADY granted Accessibility
            // permission. Calling `AXUIElementCopyAttributeValue` while untrusted triggers
            // macOS's scary "Device Control and Data Access" TCC prompt — an IME must NEVER
            // trigger that dialog unprompted.
            if AXIsProcessTrusted() {
                let pid = frontApp.processIdentifier
                let chromeName = appName
                axInFlight = true
                Self.axQueue.async { [weak self] in
                    let sample = Self.readFocusedContextOffMain(pid: pid)
                    DispatchQueue.main.async {
                        guard let self else { return }
                        self.axInFlight = false
                        guard !IsSecureEventInputEnabled() else { return }
                        if let title = sample.windowTitle,
                           !title.isEmpty,
                           title.caseInsensitiveCompare(chromeName) != .orderedSame,
                           title != self.lastWindowTitle
                        {
                            self.lastWindowTitle = title
                            sink(title)
                        }
                        if let snippet = sample.focusedSnippet, !snippet.isEmpty {
                            let h = snippet.hashValue
                            if h != self.lastFocusedSnapshotHash {
                                self.lastFocusedSnapshotHash = h
                                sink(snippet)
                            }
                        }
                    }
                }
            }
        }
    }

    private struct OffMainAXSample: Sendable {
        let windowTitle: String?
        let focusedSnippet: String?
    }

    private nonisolated static func readFocusedContextOffMain(pid: pid_t) -> OffMainAXSample {
        guard AXIsProcessTrusted() else {
            return OffMainAXSample(windowTitle: nil, focusedSnippet: nil)
        }
        let appEl = AXUIElementCreateApplication(pid)
        // Strict 80 ms messaging timeout so a busy/unresponsive client never stalls the utility
        // queue or accumulates AX requests.
        AXUIElementSetMessagingTimeout(appEl, 0.08)

        var windowTitle: String?
        var docHint: String?
        var winRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(
            appEl,
            kAXFocusedWindowAttribute as CFString,
            &winRef
        ) == .success,
            let winRef,
            CFGetTypeID(winRef) == AXUIElementGetTypeID()
        {
            let winEl = unsafeDowncast(winRef, to: AXUIElement.self)
            AXUIElementSetMessagingTimeout(winEl, 0.08)
            var titleRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(
                winEl,
                kAXTitleAttribute as CFString,
                &titleRef
            ) == .success,
                let title = titleRef as? String
            {
                let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.count >= 2 && trimmed.count <= 240 {
                    windowTitle = trimmed
                }
            }
            var docRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(
                winEl,
                kAXDocumentAttribute as CFString,
                &docRef
            ) == .success,
                let doc = docRef as? String
            {
                let trimmed = doc.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.count >= 2 && trimmed.count <= 240 {
                    docHint = trimmed
                }
            }
        }

        // Read focused element tail text ONLY when strictly non-secure so L1 Working Memory sees
        // active domain entities (`Open Library`, `ISBN`, `RFC`, `Claude Haiku`, `Synapse`, ...)
        // in editors, browsers, and terminals without ever touching password fields.
        var focusedParts: [String] = []
        if let docHint {
            focusedParts.append(docHint)
        }
        var focusedRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(
            appEl,
            kAXFocusedUIElementAttribute as CFString,
            &focusedRef
        ) == .success,
            let focusedRef,
            CFGetTypeID(focusedRef) == AXUIElementGetTypeID()
        {
            let el = unsafeDowncast(focusedRef, to: AXUIElement.self)
            AXUIElementSetMessagingTimeout(el, 0.08)
            var roleRef: CFTypeRef?
            var subroleRef: CFTypeRef?
            _ = AXUIElementCopyAttributeValue(el, kAXRoleAttribute as CFString, &roleRef)
            _ = AXUIElementCopyAttributeValue(el, kAXSubroleAttribute as CFString, &subroleRef)
            let role = (roleRef as? String) ?? ""
            let subrole = (subroleRef as? String) ?? ""
            let isSecure = role.localizedCaseInsensitiveContains("secure")
                || subrole.localizedCaseInsensitiveContains("secure")
                || subrole.localizedCaseInsensitiveContains("password")
            if !isSecure {
                var selRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(
                    el,
                    kAXSelectedTextAttribute as CFString,
                    &selRef
                ) == .success,
                    let sel = selRef as? String
                {
                    let trimmed = sel.trimmingCharacters(in: .whitespacesAndNewlines)
                    if trimmed.count >= 2 {
                        focusedParts.append(String(trimmed.suffix(400)))
                    }
                }
                var valRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(
                    el,
                    kAXValueAttribute as CFString,
                    &valRef
                ) == .success,
                    let val = valRef as? String
                {
                    let trimmed = val.trimmingCharacters(in: .whitespacesAndNewlines)
                    if trimmed.count >= 2 {
                        focusedParts.append(String(trimmed.suffix(1200)))
                    }
                }
            }
        }

        let focusedSnippet = focusedParts.isEmpty ? nil : focusedParts.joined(separator: "\n")
        return OffMainAXSample(windowTitle: windowTitle, focusedSnippet: focusedSnippet)
    }
}
