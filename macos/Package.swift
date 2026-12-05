// swift-tools-version: 6.0
import Foundation
import PackageDescription

// Which engine the linked `libchime_ffi.a` carries: `mlx` (default, today's build) or `candle`
// (`make BACKEND=candle swift-build`: `cargo build -p chime-ffi --no-default-features --features
// neural-candle,voice-candle,rewrite-candle`). The MLX static library is C++ and needs libc++; the
// candle one is Rust plus the Metal/Accelerate frameworks and links without it.
let chimeBackend = ProcessInfo.processInfo.environment["CHIME_BACKEND"] ?? "mlx"

var chimeLinkerSettings: [LinkerSetting] = [
    .linkedLibrary("chime_ffi"),
    .linkedLibrary("sqlite3")
]
if chimeBackend != "candle" {
    chimeLinkerSettings.append(.linkedLibrary("c++"))
}
chimeLinkerSettings += [
    .linkedFramework("AppKit"),
    .linkedFramework("AVFoundation"),
    .linkedFramework("SwiftUI"),
    .linkedFramework("InputMethodKit"),
    .linkedFramework("Carbon"),
    .linkedFramework("CoreML"),
    .linkedFramework("Metal"),
    .linkedFramework("Accelerate"),
    .linkedFramework("Foundation"),
    .linkedFramework("UniformTypeIdentifiers")
]

let package = Package(
    name: "ChimeIME",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "ChimeIME", targets: ["ChimeIME"])
    ],
    targets: [
        .target(
            name: "CChimeFFI",
            path: "Sources/CChimeFFI",
            publicHeadersPath: "include"
        ),
        .executableTarget(
            name: "ChimeIME",
            dependencies: ["CChimeFFI"],
            path: "Sources/ChimeIME",
            linkerSettings: chimeLinkerSettings
        ),
        .testTarget(name: "ChimeIMETests", dependencies: ["ChimeIME"])
    ]
)
