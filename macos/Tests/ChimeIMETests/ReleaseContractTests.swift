import CChimeFFI
import Foundation
import XCTest
@testable import ChimeIME

/// L0 end-to-end Rust <-> Swift C-ABI contract, version-lockstep, and release-manifest tests.
final class ReleaseContractTests: XCTestCase {
    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // ChimeIMETests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // repo root
    }

    func testCAbiConfigStatusKeystrokeAndSyncRoundTrip() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-swift-ffi-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let handle: OpaquePointer? = tempDir.path.withCString { supportC in
            chime_engine_new_with_dirs(supportC, nil)
        }
        guard let engine = handle else {
            XCTFail("chime_engine_new_with_dirs returned nil")
            return
        }
        defer { chime_engine_free(engine) }

        // 1. Default config JSON decodes cleanly into ChimeConfigDTO with v0.26+ defaults
        let cfgPtr = try XCTUnwrap(chime_get_config_json(engine))
        defer { chime_string_free(cfgPtr) }
        let cfgData = try XCTUnwrap(String(cString: cfgPtr).data(using: .utf8))
        var cfg = try JSONDecoder().decode(ChimeConfigDTO.self, from: cfgData)
        XCTAssertTrue(cfg.fuzzy.ue_ve, "ue <-> ve should default ON for new installs")
        XCTAssertFalse(cfg.fuzzy.z_zh, "traditional fuzzy flags should default OFF for new installs")
        XCTAssertFalse(cfg.fuzzy.en_eng)
        XCTAssertEqual(cfg.candidate_theme, "system")

        // 2. Round-trip config mutation back into Rust (including v0.31.0 fields: 28pt font,
        // apple_native theme, network_proxy, date_time_shortcuts, allow_clipboard_fallback)
        cfg.candidate_theme = "apple_native"
        cfg.candidate_font_size = 28
        cfg.page_size = 7
        cfg.network_proxy = "http://127.0.0.1:7890"
        cfg.date_time_shortcuts = false
        cfg.voice.allow_clipboard_fallback = true
        cfg.voice.auto_unload_idle = true
        cfg.voice.idle_unload_minutes = 15
        let encodedCfg = try JSONEncoder().encode(cfg)
        let encodedStr = try XCTUnwrap(String(data: encodedCfg, encoding: .utf8))
        let setOk = encodedStr.withCString { chime_set_config_json(engine, $0) }
        XCTAssertTrue(setOk, "chime_set_config_json must accept Swift-encoded ChimeConfigDTO")

        let cfgPtr2 = try XCTUnwrap(chime_get_config_json(engine))
        defer { chime_string_free(cfgPtr2) }
        let cfg2 = try JSONDecoder().decode(
            ChimeConfigDTO.self,
            from: try XCTUnwrap(String(cString: cfgPtr2).data(using: .utf8))
        )
        XCTAssertEqual(cfg2.candidate_theme, "apple_native")
        XCTAssertEqual(cfg2.candidate_font_size, 28)
        XCTAssertEqual(cfg2.page_size, 7)
        XCTAssertEqual(cfg2.network_proxy, "http://127.0.0.1:7890")
        XCTAssertFalse(cfg2.date_time_shortcuts)
        XCTAssertTrue(cfg2.voice.allow_clipboard_fallback)
        XCTAssertTrue(cfg2.voice.auto_unload_idle)
        XCTAssertEqual(cfg2.voice.idle_unload_minutes, 15)

        // 3. Engine status JSON decodes cleanly into ChimeStatusDTO
        let statusPtr = try XCTUnwrap(chime_get_status_json(engine))
        defer { chime_string_free(statusPtr) }
        let status = try JSONDecoder().decode(
            ChimeStatusDTO.self,
            from: try XCTUnwrap(String(cString: statusPtr).data(using: .utf8))
        )
        XCTAssertEqual(status.scheme, "full")

        // 4. Keystroke round-trip decodes cleanly into ChimeResponse
        let sid = "com.apple.TextEdit".withCString { chime_session_create(engine, $0) }
        XCTAssertGreaterThan(sid, 0)
        defer { chime_session_destroy(engine, sid) }

        let keyPtr = try XCTUnwrap(chime_process_key(engine, sid, UInt8(ascii: "n"), 45, false, false, false))
        defer { chime_string_free(keyPtr) }
        let resp = try JSONDecoder().decode(
            ChimeResponse.self,
            from: try XCTUnwrap(String(cString: keyPtr).data(using: .utf8))
        )
        XCTAssertTrue(resp.handled)
        XCTAssertEqual(resp.preedit_text, "n")

        // 5. User sync export/import round-trip across C-ABI
        let syncPtr = try XCTUnwrap(chime_export_user_sync_json(engine))
        defer { chime_string_free(syncPtr) }
        let syncJson = String(cString: syncPtr)
        let importPtr = try XCTUnwrap(syncJson.withCString { chime_import_user_sync_json(engine, $0) })
        defer { chime_string_free(importPtr) }
        let report = try JSONDecoder().decode(
            ChimeEngineBridge.UserSyncImportReport.self,
            from: try XCTUnwrap(String(cString: importPtr).data(using: .utf8))
        )
        XCTAssertEqual(report.habits_merged, 0)

        // 6. Cross-modal live context entity bus C-ABI round-trip + secret rejection
        let secretCount = "export API_KEY=sk-proj-secret123456".withCString {
            chime_ingest_live_context_text(engine, $0)
        }
        XCTAssertEqual(secretCount, 0)
        let ingestedCount = "BidirEditTagger.rs — Clade 陈晓岚".withCString {
            chime_ingest_live_context_text(engine, $0)
        }
        XCTAssertGreaterThanOrEqual(ingestedCount, 3)
        let biasPtr = try XCTUnwrap("".withCString { chime_voice_bias_prompt(engine, sid, $0) })
        defer { chime_string_free(biasPtr) }
        let biasPrompt = String(cString: biasPtr)
        XCTAssertTrue(biasPrompt.contains("BidirEditTagger"), "biasPrompt=\(biasPrompt)")
        XCTAssertTrue(biasPrompt.contains("陈晓岚"), "biasPrompt=\(biasPrompt)")
        chime_clear_live_context(engine)
    }

    func testAllCandidateThemesResolveDistinctlyAndFallbackSafely() {
        let ids = ["system", "apple_native", "mist_blue", "celadon", "rice_paper", "sakura_mist", "ink_slate"]
        let resolved = ids.map { CandidateThemePalette.resolve($0) }
        XCTAssertEqual(Set(resolved).count, 7)
        XCTAssertEqual(CandidateThemePalette.resolve("apple_native").selectedPrimaryText, .white)
        XCTAssertEqual(CandidateThemePalette.resolve("nonexistent_theme"), .system)
    }

    func testNetworkProxyParsingSupportsHttpSocksAndRejectsInvalid() {
        XCTAssertNil(ChimeNetworkProxy.proxyDictionary(from: ""))
        XCTAssertNil(ChimeNetworkProxy.proxyDictionary(from: "   "))
        XCTAssertNil(ChimeNetworkProxy.proxyDictionary(from: "ftp://127.0.0.1:21"))
        XCTAssertNil(ChimeNetworkProxy.proxyDictionary(from: "not-a-proxy"))

        let httpDict = ChimeNetworkProxy.proxyDictionary(from: "http://127.0.0.1:7890")
        XCTAssertEqual(httpDict?[kCFNetworkProxiesHTTPProxy as String] as? String, "127.0.0.1")
        XCTAssertEqual(httpDict?[kCFNetworkProxiesHTTPPort as String] as? Int, 7890)
        XCTAssertEqual(httpDict?[kCFNetworkProxiesHTTPSPort as String] as? Int, 7890)

        let bareDict = ChimeNetworkProxy.proxyDictionary(from: "127.0.0.1:7891")
        XCTAssertEqual(bareDict?[kCFNetworkProxiesHTTPPort as String] as? Int, 7891)

        let socksDict = ChimeNetworkProxy.proxyDictionary(from: "socks5://127.0.0.1:1080")
        XCTAssertEqual(socksDict?[kCFNetworkProxiesSOCKSProxy as String] as? String, "127.0.0.1")
        XCTAssertEqual(socksDict?[kCFNetworkProxiesSOCKSPort as String] as? Int, 1080)
    }

    func testReleaseManifestAndBundleVersionsStayInLockstep() throws {
        let root = repoRootURL()

        // 1. Parse Info.plist version
        let plistData = try Data(contentsOf: root.appendingPathComponent("macos/Resources/Info.plist"))
        let plist = try XCTUnwrap(
            PropertyListSerialization.propertyList(from: plistData, format: nil) as? [String: Any]
        )
        let appVersion = try XCTUnwrap(plist["CFBundleShortVersionString"] as? String)

        // 2. Cargo.toml workspace version matches Info.plist
        let cargoToml = try String(contentsOf: root.appendingPathComponent("Cargo.toml"), encoding: .utf8)
        XCTAssertTrue(
            cargoToml.contains("version = \"\(appVersion)\""),
            "Cargo.toml workspace version must match macos/Resources/Info.plist (\(appVersion))"
        )

        // 3. ios/project.yml MARKETING_VERSION matches Info.plist
        let iosProject = try String(contentsOf: root.appendingPathComponent("ios/project.yml"), encoding: .utf8)
        XCTAssertTrue(
            iosProject.contains("MARKETING_VERSION: \"\(appVersion)\""),
            "ios/project.yml MARKETING_VERSION must match macos/Resources/Info.plist (\(appVersion))"
        )

        // 4. site/releases-manifest.json parses cleanly into ChimeReleaseManifest
        let manifestData = try Data(contentsOf: root.appendingPathComponent("site/releases-manifest.json"))
        let manifest = try JSONDecoder().decode(ChimeReleaseManifest.self, from: manifestData)
        XCTAssertFalse(manifest.version.isEmpty)
        XCTAssertEqual(manifest.pkg_sha256.count, 64)
        XCTAssertEqual(manifest.zip_sha256.count, 64)
        XCTAssertEqual(manifest.app_zip_sha256?.count, 64)
        XCTAssertGreaterThan(manifest.app_zip_bytes ?? 0, 5_000_000)
    }
}
