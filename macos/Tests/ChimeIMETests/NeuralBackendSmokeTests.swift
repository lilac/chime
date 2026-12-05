import CChimeFFI
import Foundation
import XCTest
@testable import ChimeIME

/// Keyboard-path smoke test through the C ABI for whichever engine the linked `libchime_ffi.a`
/// carries: MLX by default, candle with `make BACKEND=candle swift-test`. It drives the compiled
/// dictionary, the neural Route-A beam search and the async re-rank poll exactly as
/// `ChimeEngineBridge` does (`chime_engine_new_with_dirs`, `chime_process_key`,
/// `chime_poll_async_rerank`), so it proves that the engine behind the static library loads the
/// shipped model pack and answers keystrokes, without any metallib when the engine is candle.
///
/// Skipped unless `CHIME_SMOKE_RESOURCES_DIR` names a bundle `Resources` directory that holds
/// `core.imedict` and `neural/` (a built `Chime.app/Contents/Resources`, or a directory of
/// symlinks to them). The first run of a candle build compiles its Metal kernels (about 15 s).
final class NeuralBackendSmokeTests: XCTestCase {
    private func decodeResponse(_ raw: UnsafeMutablePointer<CChar>?) throws -> ChimeResponse? {
        guard let raw else { return nil }
        defer { chime_string_free(raw) }
        return try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: raw).utf8))
    }

    func testRouteATopOneThroughTheCAbi() throws {
        guard let resources = ProcessInfo.processInfo.environment["CHIME_SMOKE_RESOURCES_DIR"],
              !resources.isEmpty
        else {
            throw XCTSkip("set CHIME_SMOKE_RESOURCES_DIR to a Resources directory with core.imedict and neural/")
        }
        let support = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-swift-smoke-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: support) }

        let handle: OpaquePointer? = support.path.withCString { supportC in
            resources.withCString { resourcesC in chime_engine_new_with_dirs(supportC, resourcesC) }
        }
        let engine = try XCTUnwrap(handle, "chime_engine_new_with_dirs returned nil")
        defer { chime_engine_free(engine) }

        let statusPtr = try XCTUnwrap(chime_get_status_json(engine))
        defer { chime_string_free(statusPtr) }
        let status = try JSONDecoder().decode(
            ChimeStatusDTO.self,
            from: Data(String(cString: statusPtr).utf8)
        )
        XCTAssertTrue(status.neural_loaded, "the neural reranker must load from \(resources)/neural")
        XCTAssertGreaterThan(status.word_entries, 50_000, "core.imedict must be mounted")

        let sid = "com.apple.TextEdit".withCString { chime_session_create(engine, $0) }
        XCTAssertGreaterThan(sid, 0)
        defer { chime_session_destroy(engine, sid) }

        let input = "jintianzhenkaixin"
        let expected = "今天真开心"
        for ascii in input.utf8 {
            let keyPtr = chime_process_key(engine, sid, ascii, 0, false, false, false)
            _ = try decodeResponse(keyPtr)
        }

        // The Route-A result arrives asynchronously; the bridge polls on a timer, so do the same.
        var top = ""
        let deadline = Date().addingTimeInterval(90)
        while Date() < deadline, top != expected {
            if let updated = try decodeResponse(chime_poll_async_rerank(engine, sid)),
               let first = updated.candidates.first {
                top = first.text
            }
            if top != expected { Thread.sleep(forTimeInterval: 0.02) }
        }
        XCTAssertEqual(top, expected, "Route-A top candidate of \(input)")
    }
}
