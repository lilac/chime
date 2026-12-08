#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IOS_DIR="${ROOT_DIR}/ios"
OUT_DIR="${IOS_DIR}/Frameworks"
STAGE_DIR="${ROOT_DIR}/dist/ios-xcframework-stage"
TARGET_DIR="$(cargo metadata --manifest-path "${ROOT_DIR}/Cargo.toml" --format-version 1 --no-deps | jq -r .target_directory)"

MODE="${1:-ime}"

build_ime_xcframework() {
    echo "==> Building pure-Rust IME static library for aarch64-apple-ios (0 Metal)..."
    IPHONEOS_DEPLOYMENT_TARGET=17.0 \
        cargo build --manifest-path "${ROOT_DIR}/Cargo.toml" \
            --release -p chime-ffi --no-default-features --target aarch64-apple-ios

    echo "==> Building pure-Rust IME static library for aarch64-apple-ios-sim (0 Metal)..."
    IPHONEOS_DEPLOYMENT_TARGET=17.0 \
        cargo build --manifest-path "${ROOT_DIR}/Cargo.toml" \
            --release -p chime-ffi --no-default-features --target aarch64-apple-ios-sim

    local dev_lib="${TARGET_DIR}/aarch64-apple-ios/release/libchime_ffi.a"
    local sim_lib="${TARGET_DIR}/aarch64-apple-ios-sim/release/libchime_ffi.a"

    rm -rf "${STAGE_DIR}/ime" "${OUT_DIR}/ChimeIME.xcframework"
    mkdir -p "${STAGE_DIR}/ime/headers/ChimeIME" "${STAGE_DIR}/ime/device" "${STAGE_DIR}/ime/sim" "${OUT_DIR}"

    cp "${ROOT_DIR}/crates/ffi/include/chime_ffi.h" "${STAGE_DIR}/ime/headers/ChimeIME/chime_ffi.h"
    cat > "${STAGE_DIR}/ime/headers/ChimeIME/module.modulemap" <<'EOF'
module ChimeIME {
    header "chime_ffi.h"
    link "sqlite3"
    export *
}
EOF

    cp "${dev_lib}" "${STAGE_DIR}/ime/device/libchime_ime_ios.a"
    cp "${sim_lib}" "${STAGE_DIR}/ime/sim/libchime_ime_ios.a"

    echo "==> Packaging ChimeIME.xcframework..."
    xcodebuild -create-xcframework \
        -library "${STAGE_DIR}/ime/device/libchime_ime_ios.a" \
        -headers "${STAGE_DIR}/ime/headers" \
        -library "${STAGE_DIR}/ime/sim/libchime_ime_ios.a" \
        -headers "${STAGE_DIR}/ime/headers" \
        -output "${OUT_DIR}/ChimeIME.xcframework"

    echo "==> Packaged ${OUT_DIR}/ChimeIME.xcframework"
    ls -lh "${STAGE_DIR}/ime/device/libchime_ime_ios.a" "${STAGE_DIR}/ime/sim/libchime_ime_ios.a"
}

build_voice_xcframework() {
    echo "==> Building zero-MLX Native Metal 3.1 Voice static library for aarch64-apple-ios..."
    IPHONEOS_DEPLOYMENT_TARGET=17.0 \
        cargo build --manifest-path "${ROOT_DIR}/Cargo.toml" \
            --release -p chime-ffi --no-default-features --features voice-mlx --target aarch64-apple-ios

    local dev_lib="${TARGET_DIR}/aarch64-apple-ios/release/libchime_ffi.a"

    rm -rf "${STAGE_DIR}/voice" "${OUT_DIR}/ChimeVoice.xcframework"
    mkdir -p "${STAGE_DIR}/voice/headers/ChimeVoice" "${STAGE_DIR}/voice/device" "${OUT_DIR}"

    cp "${ROOT_DIR}/crates/ffi/include/chime_ffi.h" "${STAGE_DIR}/voice/headers/ChimeVoice/chime_ffi.h"
    cat > "${STAGE_DIR}/voice/headers/ChimeVoice/module.modulemap" <<'EOF'
module ChimeVoice {
    header "chime_ffi.h"
    link "sqlite3"
    link "objc"
    link framework "Metal"
    link framework "Accelerate"
    link framework "Foundation"
    export *
}
EOF

    cp "${dev_lib}" "${STAGE_DIR}/voice/device/libchime_voice_ios.a"

    xcodebuild -create-xcframework \
        -library "${STAGE_DIR}/voice/device/libchime_voice_ios.a" \
        -headers "${STAGE_DIR}/voice/headers" \
        -output "${OUT_DIR}/ChimeVoice.xcframework"

    echo "==> Packaged ${OUT_DIR}/ChimeVoice.xcframework (zero-MLX Native Metal 3.1)"
    ls -lh "${STAGE_DIR}/voice/device/libchime_voice_ios.a"
}

case "${MODE}" in
    ime)
        build_ime_xcframework
        ;;
    voice)
        build_voice_xcframework
        ;;
    *)
        echo "Usage: $0 [ime|voice]" >&2
        exit 1
        ;;
esac
