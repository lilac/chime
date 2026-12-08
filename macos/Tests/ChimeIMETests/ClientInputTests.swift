import AppKit
import XCTest
@testable import ChimeIME

final class ClientInputTests: XCTestCase {
    func testClickToFocusIsNotAKey() throws {
        for type: NSEvent.EventType in [.leftMouseDown, .rightMouseDown] {
            let click = try XCTUnwrap(NSEvent.mouseEvent(with: type, location: .zero, modifierFlags: [],
                timestamp: 0, windowNumber: 0, context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
            XCTAssertNil(ChimeKeyInput(click))
        }
    }

    func testModifiersDoNotReadCharactersButKeyDownStillDoes() throws {
        let ctrl = try XCTUnwrap(NSEvent.keyEvent(with: .flagsChanged, location: .zero, modifierFlags: .control,
            timestamp: 0, windowNumber: 0, context: nil, characters: "", charactersIgnoringModifiers: "", isARepeat: false, keyCode: 59))
        let modifier = try XCTUnwrap(ChimeKeyInput(ctrl))
        XCTAssertEqual(modifier.keyCode, 59)
        XCTAssertEqual(modifier.ascii, 0)
        XCTAssertNil(modifier.charactersIgnoringModifiers)
        XCTAssertFalse(modifier.isControlPeriod)
        let n = try XCTUnwrap(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [],
            timestamp: 0, windowNumber: 0, context: nil, characters: "n", charactersIgnoringModifiers: "n", isARepeat: false, keyCode: 45))
        XCTAssertEqual(ChimeKeyInput(n)?.ascii, 110)
        XCTAssertEqual(ChimeKeyInput(n)?.charactersIgnoringModifiers, "n")
    }

    func testShiftedBracketsPreserveActualASCIIForCornerQuotes() throws {
        let cases: [(String, UInt16, Bool, UInt8)] = [
            ("[", 0x21, false, 0x5B),
            ("]", 0x1E, false, 0x5D),
            ("{", 0x21, true, 0x7B),
            ("}", 0x1E, true, 0x7D),
        ]
        for (character, keyCode, shifted, ascii) in cases {
            let event = try XCTUnwrap(NSEvent.keyEvent(
                with: .keyDown,
                location: .zero,
                modifierFlags: shifted ? .shift : [],
                timestamp: 0,
                windowNumber: 0,
                context: nil,
                characters: character,
                charactersIgnoringModifiers: character,
                isARepeat: false,
                keyCode: keyCode
            ))
            let input = try XCTUnwrap(ChimeKeyInput(event))
            XCTAssertEqual(input.ascii, ascii)
            XCTAssertEqual(input.keyCode, keyCode)
            XCTAssertEqual(input.flags.contains(.shift), shifted)
            XCTAssertFalse(input.isControlPeriod)
            XCTAssertFalse(input.isCommandShortcut)
            XCTAssertTrue(input.shouldReadSurroundingContext)
        }
    }

    func testCommittingIsNotCancellingTheComposition() {
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: "ni"), .set("ni"))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "你", preedit: ""), .none)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "你", preedit: "hao"), .set("hao"))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "", preedit: ""), .clear)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: ""), .none)
    }

    func testTier2ConfigAndStatusDecodingBackwardsCompatible() throws {
        let legacyConfig = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data("{}".utf8))
        XCTAssertFalse(legacyConfig.tier2_enabled)
        XCTAssertEqual(legacyConfig.tier2_model_dir, "")
        XCTAssertEqual(legacyConfig.tier2_margin_threshold, 2.2, accuracy: 1e-6)
        XCTAssertEqual(legacyConfig.tier2_alpha, 0.45, accuracy: 1e-6)
        XCTAssertTrue(legacyConfig.neural_ghost_tab)
        XCTAssertTrue(legacyConfig.smart_punct_ghost)

        let tier2JSON = """
        {"tier2_enabled":true,"tier2_model_dir":"/tmp/qwen3-4b","tier2_margin_threshold":4.5,"tier2_alpha":0.75}
        """
        let decoded = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(tier2JSON.utf8))
        XCTAssertTrue(decoded.tier2_enabled)
        XCTAssertEqual(decoded.tier2_model_dir, "/tmp/qwen3-4b")
        XCTAssertEqual(decoded.tier2_margin_threshold, 4.5, accuracy: 1e-6)
        XCTAssertEqual(decoded.tier2_alpha, 0.75, accuracy: 1e-6)

        let statusJSON = """
        {"scheme":"full","pinyin_keys":10,"word_entries":20,"learned_habits":3,"neural_loaded":true,"tier2_loaded":true,"tier2_model_dir":"/tmp/qwen3-4b"}
        """
        let status = try JSONDecoder().decode(ChimeStatusDTO.self, from: Data(statusJSON.utf8))
        XCTAssertEqual(status.tier2_loaded, true)
        XCTAssertEqual(status.tier2_model_dir, "/tmp/qwen3-4b")

        let legacyStatusJSON = """
        {"scheme":"full","pinyin_keys":10,"word_entries":20,"learned_habits":3,"neural_loaded":true}
        """
        let legacyStatus = try JSONDecoder().decode(ChimeStatusDTO.self, from: Data(legacyStatusJSON.utf8))
        XCTAssertNil(legacyStatus.tier2_loaded)
    }

    func testReleaseManifestDecoupledPackVersionBackwardsCompatible() throws {
        let legacyJSON = """
        {"version":"0.17.1","pkg_sha256":"a","zip_sha256":"b","classics_sha256":"c","tech_sha256":"d"}
        """
        let legacy = try JSONDecoder().decode(ChimeReleaseManifest.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(legacy.effectivePacksVersion, "0.17.1")
        XCTAssertEqual(legacy.effectivePacksReleaseTag, "v0.17.1")

        let decoupledJSON = """
        {"version":"0.17.2","packs_version":"0.17.1","packs_release_tag":"v0.17.1","pkg_sha256":"a","zip_sha256":"b","classics_sha256":"c","tech_sha256":"d"}
        """
        let decoupled = try JSONDecoder().decode(ChimeReleaseManifest.self, from: Data(decoupledJSON.utf8))
        XCTAssertEqual(decoupled.effectivePacksVersion, "0.17.1")
        XCTAssertEqual(decoupled.effectivePacksReleaseTag, "v0.17.1")
        XCTAssertEqual(decoupled.effectiveBaseModelVersion, "0.17.1")
        XCTAssertEqual(decoupled.effectiveVoiceModelVersion, "0.19.0")
        XCTAssertFalse(ChimeUpdateManager.isVersionNewer(decoupled.effectivePacksVersion, than: "0.17.1"))

        let fourChannelJSON = """
        {
          "version":"0.19.2",
          "app_zip_url":"https://example.com/Chime-app-v0.19.2-macos-arm64.zip",
          "app_zip_sha256":"lite123",
          "app_zip_bytes":23000000,
          "base_model_version":"0.18.0",
          "base_model_url":"https://example.com/chime-base-model-v0.18.0.zip",
          "base_model_sha256":"base456",
          "base_model_bytes":135000000,
          "packs_version":"0.17.1",
          "packs_release_tag":"v0.17.1",
          "voice_model_version":"0.20.0",
          "voice_pack_url":"https://example.com/voice.zip",
          "voice_pack_sha256":"voice789",
          "voice_pack_bytes":420000000,
          "pkg_sha256":"a",
          "zip_sha256":"b",
          "classics_sha256":"c",
          "tech_sha256":"d"
        }
        """
        let fourCh = try JSONDecoder().decode(ChimeReleaseManifest.self, from: Data(fourChannelJSON.utf8))
        XCTAssertEqual(fourCh.app_zip_sha256, "lite123")
        XCTAssertEqual(fourCh.effectiveBaseModelVersion, "0.18.0")
        XCTAssertEqual(fourCh.effectiveVoiceModelVersion, "0.20.0")
        XCTAssertTrue(ChimeUpdateManager.isVersionNewer(fourCh.effectiveBaseModelVersion, than: "0.17.1"))
        XCTAssertTrue(ChimeUpdateManager.isVersionNewer(fourCh.effectiveVoiceModelVersion, than: "0.19.0"))
    }

    func testUpgradeSelfHealSkipsImkKillWhenHealthy() {
        // Healthy existing upgrade must never trigger destructive imklaunchagent kill.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: "30",
            currentBuild: "31",
            isExistingInstall: true,
            isHealthy: true
        ))
        // Broken/blank legacy existing upgrade still self-heals once.
        XCTAssertTrue(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: nil,
            currentBuild: "31",
            isExistingInstall: true,
            isHealthy: false
        ))
        // Same build never re-runs.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: "31",
            currentBuild: "31",
            isExistingInstall: true,
            isHealthy: false
        ))
        // Fresh first-time install never runs destructive self-heal.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: nil,
            currentBuild: "31",
            isExistingInstall: false,
            isHealthy: false
        ))
    }

    func testCommandShortcutsBypassSurroundingContextAndMarkAsCommand() throws {
        let cmdW = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: .command,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "w",
            charactersIgnoringModifiers: "w",
            isARepeat: false,
            keyCode: 13
        ))
        let cmdInput = try XCTUnwrap(ChimeKeyInput(cmdW))
        XCTAssertTrue(cmdInput.isCommandShortcut)
        XCTAssertFalse(cmdInput.shouldReadSurroundingContext)

        let ctrlPeriod = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: .control,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: ".",
            charactersIgnoringModifiers: ".",
            isARepeat: false,
            keyCode: 0x2F
        ))
        let ctrlInput = try XCTUnwrap(ChimeKeyInput(ctrlPeriod))
        XCTAssertFalse(ctrlInput.isCommandShortcut)
        XCTAssertTrue(ctrlInput.isControlPeriod)
        XCTAssertFalse(ctrlInput.shouldReadSurroundingContext)

        let plainW = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: [],
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "w",
            charactersIgnoringModifiers: "w",
            isARepeat: false,
            keyCode: 13
        ))
        let plainInput = try XCTUnwrap(ChimeKeyInput(plainW))
        XCTAssertFalse(plainInput.isCommandShortcut)
        XCTAssertTrue(plainInput.shouldReadSurroundingContext)
    }

    func testPreferredAsciiKeyboardLayoutIsNonEmpty() {
        let layoutId = ChimeEngineBridge.preferredAsciiKeyboardLayoutID()
        XCTAssertFalse(layoutId.isEmpty)
        XCTAssertTrue(layoutId.contains("keylayout") || layoutId == "com.apple.keylayout.ABC")
    }

    func testVoiceConfigDefaultsOffAndBackwardsCompatible() throws {
        let legacy = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data("{}".utf8))
        XCTAssertFalse(legacy.voice.enabled)
        XCTAssertTrue(legacy.voice.live_preview)
        XCTAssertTrue(legacy.voice.context_biasing)
        XCTAssertEqual(legacy.voice.hotkey, "right_option")
        XCTAssertEqual(legacy.voice.max_record_secs, 600)
        XCTAssertFalse(legacy.voice.auto_unload_idle)
        XCTAssertEqual(legacy.voice.idle_unload_minutes, 5)
        XCTAssertEqual(legacy.voice.effectiveIdleTimeoutSecs, 0)

        let longText = String(repeating: "这是一段超过三分钟的长语音测试句子，用于验证安全分片上屏绝不丢字。", count: 25)
        let chunks = ChimeVoiceController.chunkTextForIMK(longText, maxChars: 120)
        XCTAssertGreaterThan(chunks.count, 5)
        XCTAssertTrue(chunks.allSatisfy { $0.count <= 120 && !$0.isEmpty })
        XCTAssertEqual(chunks.joined(), longText)

        let customJSON = """
        {"voice":{"enabled":true,"hotkey":"fn","live_preview":false,"context_biasing":false,"max_record_secs":90,"auto_unload_idle":true,"idle_unload_minutes":15}}
        """
        let custom = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(customJSON.utf8))
        XCTAssertTrue(custom.voice.enabled)
        XCTAssertEqual(custom.voice.hotkey, "fn")
        XCTAssertFalse(custom.voice.live_preview)
        XCTAssertFalse(custom.voice.context_biasing)
        XCTAssertEqual(custom.voice.max_record_secs, 90)
        XCTAssertTrue(custom.voice.auto_unload_idle)
        XCTAssertEqual(custom.voice.idle_unload_minutes, 15)
        XCTAssertEqual(custom.voice.effectiveIdleTimeoutSecs, 900)
    }

    func testVoiceModelPackInstallAndFullCleanup() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("chime-voice-pack-test-\(UUID().uuidString)", isDirectory: true)
        let src = tmp.appendingPathComponent("source", isDirectory: true)
        let root = tmp.appendingPathComponent("voice-models", isDirectory: true)
        defer { try? fm.removeItem(at: tmp) }

        try fm.createDirectory(at: src, withIntermediateDirectories: true)
        let pack = VoiceModelPack(rootDirectory: root)
        XCTAssertFalse(pack.isInstalled)
        XCTAssertEqual(pack.totalDiskUsageBytes, 0)

        for name in VoiceModelPack.requiredFiles {
            try Data("dummy-\(name)".utf8).write(to: src.appendingPathComponent(name))
        }
        try pack.installFromLocalDirectory(src)
        XCTAssertTrue(pack.isInstalled)
        XCTAssertGreaterThan(pack.totalDiskUsageBytes, 0)

        try pack.removeAll()
        XCTAssertFalse(pack.isInstalled)
        XCTAssertEqual(pack.totalDiskUsageBytes, 0)
    }

    func testVoiceHotkeySpecDistinguishesLeftRightAnyOptionAndStrippedImkFlags() {
        let rightOpt = VoiceHotkeySpec.spec(for: "right_option")
        let leftOpt = VoiceHotkeySpec.spec(for: "left_option")
        let anyOpt = VoiceHotkeySpec.spec(for: "any_option")

        let rightFlags = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.option.rawValue | 0x40)
        let leftFlags = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.option.rawValue | 0x20)
        let strippedFlags = NSEvent.ModifierFlags.option

        XCTAssertTrue(rightOpt.isDown(keyCode: 0x3D, flags: rightFlags))
        XCTAssertFalse(rightOpt.isDown(keyCode: 0x3A, flags: leftFlags))
        XCTAssertTrue(leftOpt.isDown(keyCode: 0x3A, flags: leftFlags))
        XCTAssertFalse(leftOpt.isDown(keyCode: 0x3D, flags: rightFlags))
        XCTAssertTrue(anyOpt.isDown(keyCode: 0x3A, flags: leftFlags))
        XCTAssertTrue(anyOpt.isDown(keyCode: 0x3D, flags: rightFlags))

        // When IMK IPC strips low NX device bits and sends keyCode 0, hardware flags resolve side.
        XCTAssertTrue(rightOpt.isDown(keyCode: 0, flags: strippedFlags, hardwareRawFlags: rightFlags.rawValue))
        XCTAssertFalse(rightOpt.isDown(keyCode: 0, flags: strippedFlags, hardwareRawFlags: leftFlags.rawValue))
        XCTAssertTrue(anyOpt.isDown(keyCode: 0, flags: strippedFlags, hardwareRawFlags: 0))

        // Chord combinations must not trigger hold-to-talk.
        XCTAssertTrue(rightOpt.hasOtherChordModifiers([.option, .command]))
        XCTAssertFalse(rightOpt.hasOtherChordModifiers([.option]))
    }

    func testVoiceAudioResamplerHandlesStandardAndDegenerateRates() {
        let src48k = (0..<480).map { Float($0) / 480.0 }
        let out16k = VoiceAudioResampler.resampleMono(src48k, sourceRate: 48_000, targetRate: 16_000)
        XCTAssertEqual(out16k.count, 160)
        XCTAssertEqual(VoiceAudioResampler.resampleMono(src48k, sourceRate: 16_000, targetRate: 16_000).count, 480)
        XCTAssertTrue(VoiceAudioResampler.resampleMono(src48k, sourceRate: 0).isEmpty)
        XCTAssertTrue(VoiceAudioResampler.resampleMono(src48k, sourceRate: .nan).isEmpty)
        XCTAssertTrue(VoiceAudioResampler.resampleMono([], sourceRate: 48_000).isEmpty)
    }

    func testEditableVoiceTargetPolicyBlocksNonEditableAndAllowsInputsTerminalsAndOverlays() {
        let own = "app.tyrchen.inputmethod.Chime"

        // 1. Focused input/textarea in Chrome/Electron -> allow
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.google.Chrome",
                frontmostBundleId: "com.google.Chrome",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )),
            .allow
        )

        // 2. Non-editable webpage body (no live caret) -> block
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.google.Chrome",
                frontmostBundleId: "com.google.Chrome",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: false,
                hasValidRange: false,
                ownFirstResponderEditable: false
            )),
            .block(reason: "no_live_caret")
        )

        // 3. Blurred input in browser where selection is NSNotFound -> block even if caret cached
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.google.Chrome",
                frontmostBundleId: "com.google.Chrome",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: false,
                ownFirstResponderEditable: false
            )),
            .block(reason: "no_valid_selection")
        )

        // 4. Terminal emulator with live cursor rect and NSNotFound selection -> allow
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.mitchellh.ghostty",
                frontmostBundleId: "com.mitchellh.ghostty",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: false,
                ownFirstResponderEditable: false
            )),
            .allow
        )

        // 4b. Frontmost terminal emulator with transient missing caret rect (e.g. tab/split redraw) -> allow
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.mitchellh.ghostty",
                frontmostBundleId: "com.mitchellh.ghostty",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: false,
                hasValidRange: false,
                ownFirstResponderEditable: false
            )),
            .allow
        )

        // 5. Stale background client when user switched to Finder -> block
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.google.Chrome",
                frontmostBundleId: "com.apple.finder",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )),
            .block(reason: "background_client:com.google.Chrome!=front:com.apple.finder")
        )

        // 6. Floating Spotlight overlay (windowLevel > normal) -> allow
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.apple.Spotlight",
                frontmostBundleId: "com.apple.finder",
                ownBundleId: own,
                windowLevel: 23,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )),
            .allow
        )

        // 7. Chime Preferences window: block non-editable controls, allow text fields
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: own,
                frontmostBundleId: own,
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )),
            .block(reason: "own_non_editable_window")
        )
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: own,
                frontmostBundleId: own,
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: true
            )),
            .allow
        )

        // 8. Optional zero-prompt AX non-editable role -> block
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.apple.Notes",
                frontmostBundleId: "com.apple.Notes",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false,
                axBlockedRole: "AXButton"
            )),
            .block(reason: "ax_non_editable:AXButton")
        )
    }

    func testMinimalSuffixEditPreservesSharedPrefixAndHandlesDelete() {
        // 1. Multi-sentence `[REWRITE]` touching only sentence 2 leaves sentence 1 untouched!
        let e1 = ChimeVoiceController.minimalSuffixEdit(
            from: "先看架构。明天下午三点测发版。",
            to: "先看架构。明天下午四点测发版。"
        )
        XCTAssertEqual(e1.dropUtf16, "三点测发版。".utf16.count)
        XCTAssertEqual(e1.insertSuffix, "四点测发版。")

        // 2. Partial rollback dropping only the last sentence
        let e2 = ChimeVoiceController.minimalSuffixEdit(
            from: "先看架构。明天去公园。",
            to: "先看架构。"
        )
        XCTAssertEqual(e2.dropUtf16, "明天去公园。".utf16.count)
        XCTAssertEqual(e2.insertSuffix, "")

        // 3. Full delete (`[REWRITE]` empty)
        let e3 = ChimeVoiceController.minimalSuffixEdit(from: "机作字体。", to: "")
        XCTAssertEqual(e3.dropUtf16, "机作字体。".utf16.count)
        XCTAssertEqual(e3.insertSuffix, "")

        // 4. Pure append / no-op identical text
        let e4 = ChimeVoiceController.minimalSuffixEdit(from: "基座字体。", to: "基座字体。")
        XCTAssertEqual(e4.dropUtf16, 0)
        XCTAssertEqual(e4.insertSuffix, "")
    }
}
