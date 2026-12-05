DIST_DIR ?= $(CURDIR)/dist
RELEASE_DIR := $(DIST_DIR)/releases
PACKS_BUILD_DIR := $(DIST_DIR)/packs
APP_BUNDLE := $(DIST_DIR)/Chime.app
CORE_DICT := $(DIST_DIR)/core.imedict
NGRAMS_TSV := $(DIST_DIR)/ngrams.tsv
MULTI_LEX_TSV := $(DIST_DIR)/multi_lexicon.tsv
CLASSICS_CORE_LEX := $(DIST_DIR)/classics_core_lexicon.tsv
CLASSICS_CORE_CONT := $(DIST_DIR)/classics_core_continuations.tsv
MERGED_CORE_LEX := $(DIST_DIR)/merged_core_lexicon.tsv
BASE_NEURAL_DIR := $(DIST_DIR)/base_neural
MLX_METAL_OUT_DIR := /tmp/chime-mlx-metallib
ICONSET_DIR := $(DIST_DIR)/AppIcon.iconset
MENU_ICON_PDF := $(DIST_DIR)/menu_icon.pdf
APP_ICON_ICNS := $(DIST_DIR)/AppIcon.icns
MACOSX_DEPLOYMENT_TARGET := 14.0
export MACOSX_DEPLOYMENT_TARGET
CMAKE_OSX_DEPLOYMENT_TARGET := 14.0
export CMAKE_OSX_DEPLOYMENT_TARGET
VERSION := $(shell cargo metadata --format-version 1 --no-deps | jq -r '.packages[0].version')
BASE_MODEL_VERSION ?= 0.17.1
BASE_MODEL_RELEASE_TAG ?= v0.19.2
PACKS_VERSION ?= 0.17.1
PACKS_RELEASE_TAG ?= v0.17.1
VOICE_MODEL_VERSION ?= 0.23.0
VOICE_PRO_PACK_ID ?= pro-1.7b-a4e8d4-g64
VOICE_EDIT_TAGGER_VERSION ?= 0.25.0
VOICE_EDIT_TAGGER_ZIP := chime-voice-edit-tagger-v$(VOICE_EDIT_TAGGER_VERSION).zip
APP_LITE_BUNDLE := $(DIST_DIR)/lite/Chime.app
CARGO_TARGET_DIR := $(shell cargo metadata --format-version 1 --no-deps | jq -r .target_directory)
JIEBA_DICT := $(shell ls -1 $(HOME)/.cargo/registry/src/*/jieba-rs-*/src/data/dict.txt 2>/dev/null | tail -n 1)
LSREGISTER := /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
APP_SIGN_IDENTITY ?= $(shell security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(Developer ID Application: .*\)"/\1/p' | head -1)
INSTALLER_SIGN_IDENTITY ?= $(shell security find-identity -v -p basic 2>/dev/null | sed -n 's/.*"\(Developer ID Installer: .*\)"/\1/p' | head -1)
ASC_KEYCHAIN_SERVICE ?= chime-asc-key
NOTARY_PROFILE ?=

define run-notarytool
@set -eu; \
if [ -n "$(NOTARY_PROFILE)" ]; then \
	xcrun notarytool submit "$(1)" --keychain-profile "$(NOTARY_PROFILE)" --wait; \
else \
	item=$$(security find-generic-password -s "$(ASC_KEYCHAIN_SERVICE)" 2>/dev/null) || { echo "Missing notary credentials: set NOTARY_PROFILE or ASC_KEYCHAIN_SERVICE"; exit 1; }; \
	key_id=$$(printf '%s\n' "$$item" | sed -n 's/.*"acct"<blob>="\(.*\)"/\1/p'); \
	issuer=$$(printf '%s\n' "$$item" | sed -n 's/.*"icmt"<blob>="\(.*\)"/\1/p'); \
	dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; umask 077; \
	security find-generic-password -s "$(ASC_KEYCHAIN_SERVICE)" -w | base64 -D > "$$dir/AuthKey_$$key_id.p8"; \
	xcrun notarytool submit "$(1)" --key "$$dir/AuthKey_$$key_id.p8" --key-id "$$key_id" --issuer "$$issuer" --wait; \
fi
endef

# ---------------------------------------------------------------------------------------------------
# Compute backend of the Rust neural engines: `make BACKEND=candle <target>`.
#   mlx     (default) today's engine, MLX Metal. Needs the Xcode Metal toolchain at build time and ships
#           mlx.metallib inside Chime.app (the macOS 14.0 AIR checks below apply).
#   candle  portable engine: CPU everywhere, Metal + Accelerate on Apple Silicon. No MLX, no metallib,
#           no libc++ in the link line, no Xcode needed for the Rust build. Selected with explicit
#           -p / --features because a plain `--workspace` build always compiles the MLX kit on Apple
#           (hence `--exclude chime-mlx`) and every engine crate defaults to `mlx`.
# BACKEND=mlx expands every recipe below to exactly the text it had before the switch existed (compare
# `make -n <target>`); the other backend-independent targets (fmt, gate, paper, ios-*, ...) ignore it.
# The candle engines read the same model packs as MLX (MLX-affine safetensors): nothing else changes.
#
# The bench-* targets append a row to the tracked ledger benchmarks/history.jsonl. The tag says which
# engine produced it: BENCH_TAG_SUFFIX is empty for MLX (every tag already in the ledger is an MLX tag,
# and the MLX recipes keep their text) and `-candle` for candle, e.g. `v0.27.0-route-a-dev-candle`, so a
# candle run is never mistaken for the MLX row of the same version. `chime bench` also ends the row of
# any engine other than MLX with a `"backend"` field (`chime bench --help`, option --record).
# ---------------------------------------------------------------------------------------------------
BACKEND ?= mlx
CANDLE_ENGINE_FEATURES := chime-neural/candle,chime-voice/candle,chime-rewrite/candle,chime-core/backend-candle,chime-cli/candle,chime-ffi/neural-candle,chime-ffi/voice-candle,chime-ffi/rewrite-candle
CANDLE_WORKSPACE := --workspace --exclude chime-mlx --no-default-features
ifeq ($(BACKEND),mlx)
CARGO_BACKEND_ENV := MLX_RS_METAL_PATH="$(MLX_METAL_OUT_DIR)"
CARGO_BACKEND_TEST_ENV := $(CARGO_BACKEND_ENV)
CARGO_WS_BUILD := --workspace
CARGO_WS_TEST := --workspace --all-features
CARGO_WS_LINT := --workspace --all-targets --all-features
CARGO_CLI := -p chime-cli
CARGO_FFI := -p chime-ffi
BENCH_TAG_SUFFIX :=
CANDLE_FORK_CHECK :=
else ifeq ($(BACKEND),candle)
CARGO_BACKEND_ENV :=
CARGO_BACKEND_TEST_ENV :=
# On macOS the Metal kernels of the candle engine are compiled AHEAD OF TIME, when the build runs, with
# Xcode's Metal compiler (crates/candle/warmup/README.md): a build without the compiler leaves every
# process to compile them when it first runs them (3 to 6 s per engine, 6 to 12 s for a cold start), so
# every cargo call of a candle recipe says CANDLE_METAL_AOT=require (a missing compiler, or a library that
# does not compile, is a build error instead of a warning) and the test call also says CHIME_REQUIRE_AOT=1
# (the AOT coverage tests fail instead of skipping when the build has no precompiled kernels).
# `make BACKEND=candle CANDLE_AOT=off ...` is the opt-out for a development machine without the Metal
# toolchain; never for a release. The compiler is taken from Xcode without changing the global selection:
# DEVELOPER_DIR of the environment wins, else /Applications/Xcode.app is used when the selected developer
# directory (for instance the Command Line Tools) has no Metal compiler. Other hosts have no Metal.
ifeq ($(shell uname -s),Darwin)
CANDLE_AOT ?= require
ifneq ($(filter $(CANDLE_AOT),require off),$(CANDLE_AOT))
$(error Unsupported CANDLE_AOT '$(CANDLE_AOT)': use require (default) or off)
endif
CARGO_BACKEND_ENV := CANDLE_METAL_AOT=$(CANDLE_AOT)
ifeq ($(CANDLE_AOT),require)
CARGO_BACKEND_TEST_ENV := $(CARGO_BACKEND_ENV) CHIME_REQUIRE_AOT=1
else
CARGO_BACKEND_TEST_ENV := $(CARGO_BACKEND_ENV)
endif
ifeq ($(origin DEVELOPER_DIR),undefined)
ifeq ($(shell xcrun --sdk macosx --find metal 2>/dev/null),)
ifneq ($(wildcard /Applications/Xcode.app/Contents/Developer),)
export DEVELOPER_DIR := /Applications/Xcode.app/Contents/Developer
endif
endif
endif
endif
CARGO_WS_BUILD := $(CANDLE_WORKSPACE) --features $(CANDLE_ENGINE_FEATURES)
CARGO_WS_TEST := $(CANDLE_WORKSPACE) --features $(CANDLE_ENGINE_FEATURES),chime-neural/conformance
CARGO_WS_LINT := $(CANDLE_WORKSPACE) --all-targets --features $(CANDLE_ENGINE_FEATURES),chime-neural/conformance
CARGO_CLI := -p chime-cli --no-default-features --features candle
CARGO_FFI := -p chime-ffi --no-default-features --features neural-candle,voice-candle,rewrite-candle
BENCH_TAG_SUFFIX := -candle
# The kit needs the candle fork (crates/candle/README.md, tools/ci/fork-config.sh): a recipe that builds
# or runs cargo for it depends on this check, which says so before cargo fails inside the kit.
CANDLE_FORK_CHECK := candle-fork-check
else
$(error Unsupported BACKEND '$(BACKEND)': use BACKEND=mlx (default) or BACKEND=candle)
endif
# macos/Package.swift reads this to drop the libc++ the MLX static library needs.
export CHIME_BACKEND := $(BACKEND)

.PHONY: build test lint fmt gate gate-fast release-gate freeze-golden-voice verify-manifest swift-test build-models build-classics-corpus build-core-dict build-icons build-voice-pack eval bench bench-dev bench-test bench-dev-10k bench-test-10k swift-build macos-bundle macos-lite-bundle build-base-model-archive build-public-packs release-artifacts release-notarize install-macos ios-rust-ime ios-rust-voice ios-stage-dict ios-gen ios-build-sim ios-build-device paper paper-arxiv homebrew-cask clean test-portable graph-guard linux-check

build: $(CANDLE_FORK_CHECK)
	@$(CARGO_BACKEND_ENV) cargo build $(CARGO_WS_BUILD) --all-targets

test: $(CANDLE_FORK_CHECK)
	@$(CARGO_BACKEND_TEST_ENV) cargo test $(CARGO_WS_TEST)

lint: $(CANDLE_FORK_CHECK)
	@cargo +nightly fmt --all -- --check
	@$(CARGO_BACKEND_ENV) cargo clippy $(CARGO_WS_LINT) -- -D warnings

fmt:
	@cargo +nightly fmt --all

gate:
	@python3 tools/local_regression_gate.py --with-rust-tests --max-wavs 8

gate-fast:
	@python3 tools/release_gate.py --mode fast

release-gate:
	@python3 tools/release_gate.py --mode full

freeze-golden-voice:
	@python3 tools/freeze_golden_voice.py

verify-manifest:
	@python3 tools/verify_release_manifest.py

swift-test: $(CANDLE_FORK_CHECK)
	@MACOSX_DEPLOYMENT_TARGET=14.0 CMAKE_OSX_DEPLOYMENT_TARGET=14.0 $(CARGO_BACKEND_ENV) cargo build --release $(CARGO_FFI)
	@cd macos && MACOSX_DEPLOYMENT_TARGET=14.0 swift test -Xlinker -L$(CARGO_TARGET_DIR)/release -Xlinker -w

build-models:
	@if [ ! -f "$(BASE_NEURAL_DIR)/model.safetensors" ] || [ ! -f "$(NGRAMS_TSV)" ] || [ ! -f "$(MULTI_LEX_TSV)" ]; then \
		uv run --python 3.12 --no-project --with torch --with transformers --with huggingface_hub --with safetensors --with wordfreq --with pypinyin --with mlx \
			python -I tools/distill_qwen_base.py --out-neural "$(BASE_NEURAL_DIR)" --out-ngrams "$(NGRAMS_TSV)" --out-lexicon "$(MULTI_LEX_TSV)"; \
	fi

build-classics-corpus:
	@if [ ! -f "$(CLASSICS_CORE_LEX)" ] || [ ! -f "$(CLASSICS_CORE_CONT)" ]; then \
		uv run --python 3.12 --no-project --with opencc-python-reimplemented --with pypinyin \
			python -I tools/build_classics_corpus.py --dist-dir "$(DIST_DIR)"; \
	fi

build-core-dict: build-models build-classics-corpus $(CANDLE_FORK_CHECK)
	@mkdir -p "$(DIST_DIR)"
	@if [ ! -f "$(MULTI_LEX_TSV)" ] || [ tools/calibrate_modern_lexicon.py -nt "$(MULTI_LEX_TSV)" ] || [ crates/lexicon/data/polyphones.yaml -nt "$(MULTI_LEX_TSV)" ]; then \
		uv run --python 3.12 --no-project --with torch --with transformers --with safetensors --with wordfreq --with pypinyin \
			python -I tools/calibrate_modern_lexicon.py --out "$(MULTI_LEX_TSV)" --polyphones-yaml crates/lexicon/data/polyphones.yaml; \
	fi
	@if [ ! -f "$(CORE_DICT)" ] || [ "$(MULTI_LEX_TSV)" -nt "$(CORE_DICT)" ] || [ crates/lexicon/data/closed_grammar.yaml -nt "$(CORE_DICT)" ] || [ crates/lexicon/data/english_casing.yaml -nt "$(CORE_DICT)" ] || [ crates/lexicon/data/polyphones.yaml -nt "$(CORE_DICT)" ] || [ crates/lexicon/src/base_builder.rs -nt "$(CORE_DICT)" ]; then \
		python3 -c 'import pathlib; d = pathlib.Path("$(DIST_DIR)"); m = (d/"multi_lexicon.tsv").read_text("utf-8"); c_lines = []; \
		[c_lines.append(f"{p[0]}\t{p[1]}\t{(float(p[2]) - 1.25 if len(p[0]) <= 4 else float(p[2])):.4f}") for ln in (d/"classics_core_lexicon.tsv").read_text("utf-8").splitlines() if "\t" in ln for p in [ln.split("\t")] if len(p) >= 3 and len(p[0]) >= 2]; \
		(d/"merged_core_lexicon.tsv").write_text(m + ("\n" if not m.endswith("\n") else "") + "\n".join(c_lines) + "\n", "utf-8")'; \
		if [ -n "$(JIEBA_DICT)" ] && [ -f "$(JIEBA_DICT)" ]; then \
			$(CARGO_BACKEND_ENV) cargo run --release $(CARGO_CLI) -- dict-build-base -o "$(CORE_DICT)" --jieba-dict "$(JIEBA_DICT)" --extra-tsv "$(MERGED_CORE_LEX)" --continuations "$(CLASSICS_CORE_CONT)" --ngrams "$(NGRAMS_TSV)" --min-freq 15; \
		else \
			$(CARGO_BACKEND_ENV) cargo run --release $(CARGO_CLI) -- dict-build-base -o "$(CORE_DICT)" --extra-tsv "$(MERGED_CORE_LEX)" --continuations "$(CLASSICS_CORE_CONT)" --ngrams "$(NGRAMS_TSV)"; \
		fi; \
	fi

build-icons:
	@mkdir -p "$(DIST_DIR)"
	@swift macos/Scripts/generate_icons.swift "$(MENU_ICON_PDF)" "$(ICONSET_DIR)"
	@iconutil -c icns "$(ICONSET_DIR)" -o "$(APP_ICON_ICNS)"

VOICE_SRC_DIR ?= /tmp/chime-voice-p0/qwen3-asr-0.6b
VOICE_PACK_ID := qwen3-asr-0.6b-a4e8d4-g64
VOICE_PACK_DIR := $(DIST_DIR)/voice-packs/$(VOICE_PACK_ID)

build-voice-pack:
	@mkdir -p "$(RELEASE_DIR)" "$(DIST_DIR)/voice-packs"
	@if [ ! -f "$(VOICE_SRC_DIR)/model.safetensors" ]; then \
		uv run --python 3.12 --no-project --with huggingface_hub python -c \
			'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-ASR-0.6B", local_dir="$(VOICE_SRC_DIR)")'; \
	fi
	@uv run --python 3.12 --no-project --with mlx --with numpy \
		python -I tools/quantize_qwen3_asr.py \
		--src "$(VOICE_SRC_DIR)" \
		--out "$(VOICE_PACK_DIR)" \
		--audio-bits 4 --embed-bits 8 --decoder-bits 4 --group-size 64
	@rm -f "$(RELEASE_DIR)/chime-voice-$(VOICE_PACK_ID).zip"
	@COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(VOICE_PACK_DIR)" "$(RELEASE_DIR)/chime-voice-$(VOICE_PACK_ID).zip"
	@shasum -a 256 "$(RELEASE_DIR)/chime-voice-$(VOICE_PACK_ID).zip"

eval: build-core-dict
	@$(CARGO_BACKEND_ENV) cargo run --release $(CARGO_CLI) -- eval --dict "$(CORE_DICT)" --neural "$(BASE_NEURAL_DIR)"

bench-dev: build-core-dict
	@$(CARGO_BACKEND_ENV) cargo run --release $(CARGO_CLI) -- bench --route-a --beam-width 8 benchmarks/dev_suite.tsv --dict "$(CORE_DICT)" --neural "$(BASE_NEURAL_DIR)" --record benchmarks/history.jsonl --tag "v$(VERSION)-route-a-dev$(BENCH_TAG_SUFFIX)"

bench-test: build-core-dict
	@$(CARGO_BACKEND_ENV) cargo run --release $(CARGO_CLI) -- bench --route-a --beam-width 8 benchmarks/test_holdout.tsv --dict "$(CORE_DICT)" --neural "$(BASE_NEURAL_DIR)" --record benchmarks/history.jsonl --tag "v$(VERSION)-route-a-holdout$(BENCH_TAG_SUFFIX)"

bench-dev-10k: build-core-dict
	@$(CARGO_BACKEND_ENV) cargo run --release $(CARGO_CLI) -- bench --route-a --beam-width 8 benchmarks/dev_suite_10k.tsv --dict "$(CORE_DICT)" --neural "$(BASE_NEURAL_DIR)" --record benchmarks/history.jsonl --tag "v$(VERSION)-route-a-dev10k$(BENCH_TAG_SUFFIX)"

bench-test-10k: build-core-dict
	@$(CARGO_BACKEND_ENV) cargo run --release $(CARGO_CLI) -- bench --route-a --beam-width 8 benchmarks/test_holdout_10k.tsv --dict "$(CORE_DICT)" --neural "$(BASE_NEURAL_DIR)" --record benchmarks/history.jsonl --tag "v$(VERSION)-route-a-holdout10k$(BENCH_TAG_SUFFIX)"

bench: bench-dev bench-test

swift-build: $(CANDLE_FORK_CHECK)
ifeq ($(BACKEND),mlx)
	@mkdir -p "$(MLX_METAL_OUT_DIR)"
	@if [ ! -f "$(MLX_METAL_OUT_DIR)/mlx.metallib" ] || strings "$(MLX_METAL_OUT_DIR)/mlx.metallib" | grep -qE 'macosx(1[5-9]|2[0-9])'; then \
		echo "Rebuilding mlx-sys + mlx.metallib strictly for macOS $(MACOSX_DEPLOYMENT_TARGET)..."; \
		rm -f "$(MLX_METAL_OUT_DIR)/mlx.metallib"; \
		cargo clean --release -p mlx-sys; \
	fi
endif
	@MACOSX_DEPLOYMENT_TARGET=14.0 CMAKE_OSX_DEPLOYMENT_TARGET=14.0 $(CARGO_BACKEND_ENV) RUSTFLAGS="--remap-path-prefix=$(HOME)=~" cargo build --release $(CARGO_FFI)
ifeq ($(BACKEND),mlx)
	@test -f "$(MLX_METAL_OUT_DIR)/mlx.metallib" || { echo "Missing $(MLX_METAL_OUT_DIR)/mlx.metallib after chime-ffi build"; exit 1; }
	@! strings "$(MLX_METAL_OUT_DIR)/mlx.metallib" | grep -qE 'macosx(1[5-9]|2[0-9])' || { echo "FATAL: mlx.metallib targets macOS > 14.0; refusing to ship incompatible Metal AIR"; exit 1; }
endif
	@cd macos && MACOSX_DEPLOYMENT_TARGET=14.0 swift build -c release -Xlinker -L$(CARGO_TARGET_DIR)/release -Xlinker -w

macos-bundle: build-core-dict build-icons swift-build
	@rm -rf "$(APP_BUNDLE)"
	@mkdir -p "$(APP_BUNDLE)/Contents/MacOS" "$(APP_BUNDLE)/Contents/Resources"
	@cp macos/.build/release/ChimeIME "$(APP_BUNDLE)/Contents/MacOS/Chime"
ifeq ($(BACKEND),mlx)
	@cp "$(MLX_METAL_OUT_DIR)/mlx.metallib" "$(APP_BUNDLE)/Contents/Resources/mlx.metallib"
endif
	@cp macos/Resources/Info.plist "$(APP_BUNDLE)/Contents/Info.plist"
	@cp -R macos/Resources/en.lproj "$(APP_BUNDLE)/Contents/Resources/en.lproj"
	@cp -R macos/Resources/zh-Hans.lproj "$(APP_BUNDLE)/Contents/Resources/zh-Hans.lproj"
	@cp -R macos/Resources/zh_CN.lproj "$(APP_BUNDLE)/Contents/Resources/zh_CN.lproj"
	@cp "$(MENU_ICON_PDF)" "$(APP_BUNDLE)/Contents/Resources/menu_icon.pdf"
	@cp "$(APP_ICON_ICNS)" "$(APP_BUNDLE)/Contents/Resources/AppIcon.icns"
	@cp "$(CORE_DICT)" "$(APP_BUNDLE)/Contents/Resources/core.imedict"
	@cp macos/Resources/vad_causal_mel_fp16.safetensors "$(APP_BUNDLE)/Contents/Resources/vad_causal_mel_fp16.safetensors"
	@cp -R "$(BASE_NEURAL_DIR)" "$(APP_BUNDLE)/Contents/Resources/neural"
	@printf '{"version":"%s"}\n' "$(BASE_MODEL_VERSION)" > "$(APP_BUNDLE)/Contents/Resources/neural/version.json"
	@cp NOTICE "$(APP_BUNDLE)/Contents/Resources/NOTICE"
	@find "$(APP_BUNDLE)" -name '._*' -delete
	@chmod -R u+rwX,go+rX "$(APP_BUNDLE)"
	@xattr -cr "$(APP_BUNDLE)"
	@PLIST_VER=$$(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$(APP_BUNDLE)/Contents/Info.plist"); \
		[ "$$PLIST_VER" = "$(VERSION)" ] || { echo "FATAL: Info.plist version $$PLIST_VER != Cargo version $(VERSION)"; exit 1; }
	@! otool -L "$(APP_BUNDLE)/Contents/MacOS/Chime" | grep -q "libswift_stdio" || { echo "FATAL: Chime still links macOS 26+/15.4+ only libswift_stdio.dylib"; exit 1; }
ifeq ($(BACKEND),mlx)
	@! strings "$(APP_BUNDLE)/Contents/Resources/mlx.metallib" | grep -qE 'macosx(1[5-9]|2[0-9])' || { echo "FATAL: bundled mlx.metallib targets macOS > 14.0!"; exit 1; }
else
	@test ! -e "$(APP_BUNDLE)/Contents/Resources/mlx.metallib" || { echo "FATAL: candle bundle must not carry mlx.metallib"; exit 1; }
	@! otool -L "$(APP_BUNDLE)/Contents/MacOS/Chime" | grep -qE 'libc\+\+|libmlx' || { echo "FATAL: candle-only Chime must not link libc++/MLX"; exit 1; }
endif
	@if [ -n "$(APP_SIGN_IDENTITY)" ]; then \
		echo "Signing $(APP_BUNDLE) with $(APP_SIGN_IDENTITY) (Hardened Runtime + Timestamp)..."; \
		codesign --force --options runtime --timestamp --entitlements macos/Resources/Chime.entitlements --sign "$(APP_SIGN_IDENTITY)" "$(APP_BUNDLE)/Contents/MacOS/Chime"; \
		codesign --force --options runtime --timestamp --entitlements macos/Resources/Chime.entitlements --sign "$(APP_SIGN_IDENTITY)" "$(APP_BUNDLE)"; \
		codesign --verify --deep --strict --verbose=2 "$(APP_BUNDLE)"; \
		! codesign -d --entitlements - "$(APP_BUNDLE)" 2>/dev/null | grep -q get-task-allow || { echo "Refusing get-task-allow entitlement in Developer ID bundle"; exit 1; }; \
	else \
		codesign --force --deep --entitlements macos/Resources/Chime.entitlements --sign - "$(APP_BUNDLE)"; \
	fi
ifeq ($(BACKEND),mlx)
	@echo "Built $(APP_BUNDLE) v$(VERSION) (macOS 14.0+ compatible, bundled mlx.metallib + Qwen3 BI-12L SOUP-50 SNLM + EAGLE-1L + SmartPunct MLX Metal)"
else
	@echo "Built $(APP_BUNDLE) v$(VERSION) (macOS 14.0+ compatible, candle engine: no mlx.metallib, no libc++; Qwen3 BI-12L SOUP-50 SNLM + EAGLE-1L + SmartPunct on candle Metal/CPU)"
endif

macos-lite-bundle: macos-bundle
	@rm -rf "$(APP_LITE_BUNDLE)"
	@mkdir -p "$(dir $(APP_LITE_BUNDLE))"
	@COPYFILE_DISABLE=1 /usr/bin/ditto --norsrc --noextattr "$(APP_BUNDLE)" "$(APP_LITE_BUNDLE)"
	@rm -rf "$(APP_LITE_BUNDLE)/Contents/Resources/neural"
	@xattr -cr "$(APP_LITE_BUNDLE)"
	@if [ -n "$(APP_SIGN_IDENTITY)" ]; then \
		echo "Signing lightweight $(APP_LITE_BUNDLE) (omits Resources/neural) with $(APP_SIGN_IDENTITY)..."; \
		codesign --force --options runtime --timestamp --entitlements macos/Resources/Chime.entitlements --sign "$(APP_SIGN_IDENTITY)" "$(APP_LITE_BUNDLE)/Contents/MacOS/Chime"; \
		codesign --force --options runtime --timestamp --entitlements macos/Resources/Chime.entitlements --sign "$(APP_SIGN_IDENTITY)" "$(APP_LITE_BUNDLE)"; \
		codesign --verify --deep --strict --verbose=2 "$(APP_LITE_BUNDLE)"; \
	else \
		codesign --force --deep --entitlements macos/Resources/Chime.entitlements --sign - "$(APP_LITE_BUNDLE)"; \
	fi
	@echo "Built lightweight App-only bundle $(APP_LITE_BUNDLE) v$(VERSION)"

build-base-model-archive: build-models
	@mkdir -p "$(RELEASE_DIR)" "$(DIST_DIR)/base-model-stage/neural"
	@if [ "$(BASE_MODEL_RELEASE_TAG)" != "v$(VERSION)" ] && [ -f "$(RELEASE_DIR)/chime-base-model-v$(BASE_MODEL_VERSION).zip" ]; then \
		echo "Reusing existing base model archive for $(BASE_MODEL_RELEASE_TAG) (v$(BASE_MODEL_VERSION))"; \
	else \
		rm -rf "$(DIST_DIR)/base-model-stage/neural" "$(RELEASE_DIR)/chime-base-model-v$(BASE_MODEL_VERSION).zip"; \
		mkdir -p "$(DIST_DIR)/base-model-stage"; \
		cp -R "$(BASE_NEURAL_DIR)" "$(DIST_DIR)/base-model-stage/neural"; \
		printf '{"version":"%s"}\n' "$(BASE_MODEL_VERSION)" > "$(DIST_DIR)/base-model-stage/neural/version.json"; \
		COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(DIST_DIR)/base-model-stage/neural" "$(RELEASE_DIR)/chime-base-model-v$(BASE_MODEL_VERSION).zip"; \
		rm -rf "$(DIST_DIR)/base-model-stage"; \
	fi

build-public-packs: build-classics-corpus $(CANDLE_FORK_CHECK)
	@mkdir -p "$(PACKS_BUILD_DIR)" "$(RELEASE_DIR)"
	@if [ "$(PACKS_RELEASE_TAG)" != "v$(VERSION)" ] && [ -f "$(RELEASE_DIR)/classics-poetry.imepack.zip" ] && [ -f "$(RELEASE_DIR)/tech-developer.imepack.zip" ]; then \
		echo "Reusing existing official packs for $(PACKS_RELEASE_TAG) (v$(PACKS_VERSION)) to preserve exact published SHA-256"; \
	else \
		if [ ! -f "$(DIST_DIR)/tech_pack_lexicon.tsv" ]; then \
			uv run --python 3.12 --no-project --with jieba --with pypinyin \
				python -I tools/prepare_pack_corpora.py --dist-dir "$(DIST_DIR)"; \
		fi; \
		rm -rf "$(PACKS_BUILD_DIR)/classics-poetry.imepack" "$(PACKS_BUILD_DIR)/tech-developer.imepack"; \
		$(CARGO_BACKEND_ENV) cargo run --release $(CARGO_CLI) -- pack build "$(PACKS_BUILD_DIR)/classics-poetry.imepack" \
			--id classics-poetry \
			--name "古典诗词曲赋与成语全库" \
			--description "收录唐诗、宋词、元曲、诗经、楚辞、四书、古文名篇及新华成语歇后语共 26.6 万词条与 23.1 万条全篇 Tab 续写链，含 12L SNLM 锚定 Rank-8 古汉语 LoRA" \
			--pack-version "$(PACKS_VERSION)" \
			--routing classical \
			--lora-scale 1.0 \
			--tsv "$(DIST_DIR)/classics_pack_lexicon.tsv" \
			--continuations "$(DIST_DIR)/classics_pack_continuations.tsv" \
			$(if $(wildcard $(DIST_DIR)/classics_lora.safetensors),--lora "$(DIST_DIR)/classics_lora.safetensors",); \
		$(CARGO_BACKEND_ENV) cargo run --release $(CARGO_CLI) -- pack build "$(PACKS_BUILD_DIR)/tech-developer.imepack" \
			--id tech-developer \
			--name "开发者中英技术双语包" \
			--description "面向系统编程、Rust/Swift、端侧 AI 与云原生的中英双语术语库及 12L SNLM 锚定 Rank-8 技术语境 LoRA，在终端与 IDE 中自动满权激活" \
			--pack-version "$(PACKS_VERSION)" \
			--routing developer \
			--lora-scale 1.0 \
			--tsv "$(DIST_DIR)/tech_pack_lexicon.tsv" \
			$(if $(wildcard $(DIST_DIR)/tech_lora.safetensors),--lora "$(DIST_DIR)/tech_lora.safetensors",); \
		COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(PACKS_BUILD_DIR)/classics-poetry.imepack" "$(RELEASE_DIR)/classics-poetry.imepack.zip"; \
		COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(PACKS_BUILD_DIR)/tech-developer.imepack" "$(RELEASE_DIR)/tech-developer.imepack.zip"; \
	fi

define build-installer-pkg
@rm -rf "$(DIST_DIR)/pkg-root" "$(DIST_DIR)/component.plist" "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg"
@mkdir -p "$(DIST_DIR)/pkg-root/Library/Application Support/ChimeInstaller" "$(RELEASE_DIR)"
@COPYFILE_DISABLE=1 /usr/bin/ditto --norsrc --noextattr "$(APP_BUNDLE)" "$(DIST_DIR)/pkg-root/Library/Application Support/ChimeInstaller/Chime.app"
@find "$(DIST_DIR)/pkg-root" macos/Scripts/pkg_scripts -name '._*' -delete
@xattr -cr "$(DIST_DIR)/pkg-root" macos/Scripts/pkg_scripts
@chmod +x macos/Scripts/pkg_scripts/postinstall
@COPYFILE_DISABLE=1 /usr/bin/pkgbuild --analyze --root "$(DIST_DIR)/pkg-root" "$(DIST_DIR)/component.plist"
@/usr/bin/plutil -replace 0.BundleIsRelocatable -bool NO "$(DIST_DIR)/component.plist"
@/usr/bin/plutil -replace 0.BundleIsVersionChecked -bool NO "$(DIST_DIR)/component.plist"
@COPYFILE_DISABLE=1 /usr/bin/pkgbuild \
	--root "$(DIST_DIR)/pkg-root" \
	--component-plist "$(DIST_DIR)/component.plist" \
	--install-location "/" \
	--scripts macos/Scripts/pkg_scripts \
	--identifier "app.tyrchen.inputmethod.Chime.pkg" \
	--version "$(VERSION)" \
	$(1) \
	"$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg"
@rm -rf "$(DIST_DIR)/pkg-root" "$(DIST_DIR)/component.plist"
endef

define write-releases-manifest
	@python3 -c 'import hashlib, json, pathlib; mp = pathlib.Path("site/releases-manifest.json"); prev = json.loads(mp.read_text()) if mp.is_file() else {}; sums = dict(reversed(ln.split()) for ln in pathlib.Path("$(RELEASE_DIR)/SHA256SUMS.txt").read_text().splitlines() if ln.strip()); ln = "Chime-app-v$(VERSION)-macos-arm64.zip"; lp = pathlib.Path("$(RELEASE_DIR)") / ln; bn = "chime-base-model-v$(BASE_MODEL_VERSION).zip"; bp = pathlib.Path("$(RELEASE_DIR)") / bn; vn = "chime-voice-$(VOICE_PACK_ID).zip"; vp = pathlib.Path("$(RELEASE_DIR)") / vn; vpn = "chime-voice-$(VOICE_PRO_PACK_ID).zip"; vpp = pathlib.Path("$(RELEASE_DIR)") / vpn; etn = "$(VOICE_EDIT_TAGGER_ZIP)"; etp = pathlib.Path("$(RELEASE_DIR)") / etn; voice_bump = "$(VOICE_MODEL_VERSION)" == "$(VERSION)"; edit_tagger_bump = "$(VOICE_EDIT_TAGGER_VERSION)" == "$(VERSION)"; out = {"version": "$(VERSION)", "app_zip_url": f"https://github.com/tyrchen/chime/releases/download/v$(VERSION)/{ln}", "app_zip_sha256": sums[ln], "app_zip_bytes": lp.stat().st_size, "base_model_version": "$(BASE_MODEL_VERSION)", "base_model_url": f"https://github.com/tyrchen/chime/releases/download/$(BASE_MODEL_RELEASE_TAG)/{bn}", "base_model_sha256": sums.get(bn, prev.get("base_model_sha256", "")), "base_model_bytes": bp.stat().st_size if bp.is_file() else prev.get("base_model_bytes", 0), "packs_version": "$(PACKS_VERSION)", "packs_release_tag": "$(PACKS_RELEASE_TAG)", "pkg_sha256": sums["Chime-macos-arm64.pkg"], "zip_sha256": sums["Chime-macos-arm64.zip"], "classics_sha256": sums["classics-poetry.imepack.zip"], "tech_sha256": sums["tech-developer.imepack.zip"], "voice_model_version": "$(VOICE_MODEL_VERSION)" if (voice_bump and vp.is_file()) else prev.get("voice_model_version", "$(VOICE_MODEL_VERSION)")}; (out.update({"voice_pack_url": f"https://github.com/tyrchen/chime/releases/download/v$(VERSION)/{vn}", "voice_pack_sha256": sums.get(vn, hashlib.sha256(vp.read_bytes()).hexdigest()), "voice_pack_bytes": vp.stat().st_size}) if (voice_bump and vp.is_file()) else [out.__setitem__(k, prev[k]) for k in ("voice_pack_url", "voice_pack_sha256", "voice_pack_bytes") if k in prev]); (out.update({"voice_pro_pack_url": f"https://github.com/tyrchen/chime/releases/download/v$(VERSION)/{vpn}", "voice_pro_pack_sha256": sums.get(vpn, hashlib.sha256(vpp.read_bytes()).hexdigest()), "voice_pro_pack_bytes": vpp.stat().st_size}) if (voice_bump and vpp.is_file()) else [out.__setitem__(k, prev[k]) for k in ("voice_pro_pack_url", "voice_pro_pack_sha256", "voice_pro_pack_bytes") if k in prev]); (out.update({"voice_edit_tagger_version": "$(VOICE_EDIT_TAGGER_VERSION)", "voice_edit_tagger_url": f"https://github.com/tyrchen/chime/releases/download/v$(VERSION)/{etn}", "voice_edit_tagger_sha256": sums.get(etn, hashlib.sha256(etp.read_bytes()).hexdigest()), "voice_edit_tagger_bytes": etp.stat().st_size}) if (edit_tagger_bump and etp.is_file()) else [out.__setitem__(k, prev[k]) for k in ("voice_edit_tagger_version", "voice_edit_tagger_url", "voice_edit_tagger_sha256", "voice_edit_tagger_bytes") if k in prev]); mp.write_text(json.dumps(out, indent=2) + "\n")'
endef

release-artifacts: macos-lite-bundle build-base-model-archive build-public-packs
	$(call build-installer-pkg,$(if $(INSTALLER_SIGN_IDENTITY),--sign "$(INSTALLER_SIGN_IDENTITY)",))
	@if [ -n "$(INSTALLER_SIGN_IDENTITY)" ]; then \
		pkgutil --check-signature "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg"; \
	fi
	@COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(APP_BUNDLE)" "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.zip"
	@COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(APP_LITE_BUNDLE)" "$(RELEASE_DIR)/Chime-app-v$(VERSION)-macos-arm64.zip"
	@cp "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg" "$(RELEASE_DIR)/Chime-macos-arm64.pkg"
	@cp "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.zip" "$(RELEASE_DIR)/Chime-macos-arm64.zip"
	@cd "$(RELEASE_DIR)" && shasum -a 256 \
		"Chime-v$(VERSION)-macos-arm64.pkg" \
		"Chime-v$(VERSION)-macos-arm64.zip" \
		"Chime-app-v$(VERSION)-macos-arm64.zip" \
		"Chime-macos-arm64.pkg" \
		"Chime-macos-arm64.zip" \
		"chime-base-model-v$(BASE_MODEL_VERSION).zip" \
		"classics-poetry.imepack.zip" \
		"tech-developer.imepack.zip" > SHA256SUMS.txt
	@cd "$(RELEASE_DIR)" && for vf in "chime-voice-$(VOICE_PACK_ID).zip" "chime-voice-$(VOICE_PRO_PACK_ID).zip" "$(VOICE_EDIT_TAGGER_ZIP)"; do \
		if [ -f "$$vf" ]; then shasum -a 256 "$$vf" >> SHA256SUMS.txt; fi; \
	done
	$(call write-releases-manifest)
	@echo "Packaged release artifacts in $(RELEASE_DIR):"
	@ls -lh "$(RELEASE_DIR)"

release-notarize: macos-lite-bundle build-base-model-archive build-public-packs
	@test -n "$(APP_SIGN_IDENTITY)" || { echo "Missing Developer ID Application identity in keychain"; exit 1; }
	@test -n "$(INSTALLER_SIGN_IDENTITY)" || { echo "Missing Developer ID Installer identity in keychain"; exit 1; }
	@mkdir -p "$(RELEASE_DIR)"
	@echo "1/5 Submitting Full Chime.app to Apple Notary Service..."
	@rm -f "$(DIST_DIR)/Chime-notarize-app.zip"
	@COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(APP_BUNDLE)" "$(DIST_DIR)/Chime-notarize-app.zip"
	$(call run-notarytool,$(DIST_DIR)/Chime-notarize-app.zip)
	@rm -f "$(DIST_DIR)/Chime-notarize-app.zip"
	@echo "2/5 Stapling notarization ticket to Full Chime.app and packaging .zip..."
	@xcrun stapler staple "$(APP_BUNDLE)"
	@xcrun stapler validate "$(APP_BUNDLE)"
	@spctl --assess --type exec --verbose=4 "$(APP_BUNDLE)"
	@rm -f "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.zip"
	@COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(APP_BUNDLE)" "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.zip"
	@echo "3/5 Submitting lightweight App-only Chime.app (~22 MB) to Apple Notary Service..."
	@rm -f "$(DIST_DIR)/Chime-notarize-lite.zip"
	@COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(APP_LITE_BUNDLE)" "$(DIST_DIR)/Chime-notarize-lite.zip"
	$(call run-notarytool,$(DIST_DIR)/Chime-notarize-lite.zip)
	@rm -f "$(DIST_DIR)/Chime-notarize-lite.zip"
	@xcrun stapler staple "$(APP_LITE_BUNDLE)"
	@xcrun stapler validate "$(APP_LITE_BUNDLE)"
	@spctl --assess --type exec --verbose=4 "$(APP_LITE_BUNDLE)"
	@rm -f "$(RELEASE_DIR)/Chime-app-v$(VERSION)-macos-arm64.zip"
	@COPYFILE_DISABLE=1 /usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$(APP_LITE_BUNDLE)" "$(RELEASE_DIR)/Chime-app-v$(VERSION)-macos-arm64.zip"
	@echo "4/5 Building non-relocatable Developer ID signed .pkg installer and submitting to Apple Notary Service..."
	$(call build-installer-pkg,--sign "$(INSTALLER_SIGN_IDENTITY)")
	@pkgutil --check-signature "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg"
	$(call run-notarytool,$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg)
	@echo "5/5 Stapling notarization ticket to .pkg and running Gatekeeper assessment..."
	@xcrun stapler staple "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg"
	@xcrun stapler validate "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg"
	@spctl --assess --type install --verbose=4 "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg"
	@cp "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.pkg" "$(RELEASE_DIR)/Chime-macos-arm64.pkg"
	@cp "$(RELEASE_DIR)/Chime-v$(VERSION)-macos-arm64.zip" "$(RELEASE_DIR)/Chime-macos-arm64.zip"
	@cd "$(RELEASE_DIR)" && shasum -a 256 \
		"Chime-v$(VERSION)-macos-arm64.pkg" \
		"Chime-v$(VERSION)-macos-arm64.zip" \
		"Chime-app-v$(VERSION)-macos-arm64.zip" \
		"Chime-macos-arm64.pkg" \
		"Chime-macos-arm64.zip" \
		"chime-base-model-v$(BASE_MODEL_VERSION).zip" \
		"classics-poetry.imepack.zip" \
		"tech-developer.imepack.zip" > SHA256SUMS.txt
	@cd "$(RELEASE_DIR)" && for vf in "chime-voice-$(VOICE_PACK_ID).zip" "chime-voice-$(VOICE_PRO_PACK_ID).zip" "$(VOICE_EDIT_TAGGER_ZIP)"; do \
		if [ -f "$$vf" ]; then shasum -a 256 "$$vf" >> SHA256SUMS.txt; fi; \
	done
	$(call write-releases-manifest)
	@echo "Successfully signed, notarized, and stapled all Chime v$(VERSION) release artifacts!"
	@cat "$(RELEASE_DIR)/SHA256SUMS.txt"

install-macos: macos-bundle
	@mkdir -p "$(HOME)/Library/Input Methods"
	@rm -rf "$(HOME)/Library/Input Methods/Chime.app.new" "$(HOME)/Library/Input Methods/Chime.app.old"
	@COPYFILE_DISABLE=1 /usr/bin/ditto --norsrc --noextattr "$(APP_BUNDLE)" "$(HOME)/Library/Input Methods/Chime.app.new"
	@if [ -d "$(HOME)/Library/Input Methods/Chime.app" ]; then mv "$(HOME)/Library/Input Methods/Chime.app" "$(HOME)/Library/Input Methods/Chime.app.old"; fi
	@mv "$(HOME)/Library/Input Methods/Chime.app.new" "$(HOME)/Library/Input Methods/Chime.app"
	@rm -rf "$(HOME)/Library/Input Methods/Chime.app.old"
	@-"$(LSREGISTER)" -f -R -trusted "$(HOME)/Library/Input Methods/Chime.app"
	@-pkill -x Chime 2>/dev/null || true
	@sleep 0.4
	@/usr/bin/open -g -a "$(HOME)/Library/Input Methods/Chime.app"
	@echo "Installed and restarted Chime 拼音 v$(VERSION) at ~/Library/Input Methods/Chime.app"

ios-rust-ime:
	@bash ios/Scripts/build_xcframework.sh ime

ios-rust-voice:
	@bash ios/Scripts/build_xcframework.sh voice

ios-stage-dict:
	@mkdir -p ios/Resources
	@if [ -f "$(CORE_DICT)" ]; then \
		cp "$(CORE_DICT)" ios/Resources/core.imedict; \
		echo "Staged ios/Resources/core.imedict from $(CORE_DICT)"; \
	elif [ -f "$(CURDIR)/../chime/dist/core.imedict" ]; then \
		cp "$(CURDIR)/../chime/dist/core.imedict" ios/Resources/core.imedict; \
		echo "Staged ios/Resources/core.imedict from sibling checkout ../chime/dist/core.imedict"; \
	else \
		echo "Notice: dist/core.imedict not found; iOS build will use built-in seed lexicon until 'make build-core-dict' is run."; \
	fi

ios-gen: ios-rust-ime ios-rust-voice ios-stage-dict
	@cd ios && xcodegen generate

ios-build-sim: ios-gen
	@xcodebuild -project ios/Chime.xcodeproj -scheme Chime -sdk iphonesimulator \
		-destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO build

ios-build-device: ios-gen
	@xcodebuild -project ios/Chime.xcodeproj -scheme Chime -sdk iphoneos \
		-destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build

IOS_BUILD_DIR := $(DIST_DIR)/ios
IOS_ARCHIVE := $(IOS_BUILD_DIR)/Chime.xcarchive
IOS_EXPORT_DIR := $(IOS_BUILD_DIR)/testflight
IOS_BUILD_NUMBER ?= $(shell date -u +%Y%m%d%H%M)

define with-asc-key
@set -eu; item=$$(security find-generic-password -s "$(ASC_KEYCHAIN_SERVICE)" 2>/dev/null) || { echo "Missing App Store Connect key in login keychain ($(ASC_KEYCHAIN_SERVICE))"; exit 1; }; \
key_id=$$(echo "$$item" | sed -n 's/.*"acct"<blob>="\(.*\)"/\1/p'); \
issuer=$$(echo "$$item" | sed -n 's/.*"icmt"<blob>="\(.*\)"/\1/p'); \
dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; umask 077; \
security find-generic-password -s "$(ASC_KEYCHAIN_SERVICE)" -w | base64 -D > "$$dir/AuthKey_$$key_id.p8"; \
$(1)
endef

ios-profiles:
	@ASC_KEYCHAIN_SERVICE="$(ASC_KEYCHAIN_SERVICE)" python3 -I ios/Scripts/asc_ios.py profiles

ios-profiles-refresh:
	@ASC_KEYCHAIN_SERVICE="$(ASC_KEYCHAIN_SERVICE)" python3 -I ios/Scripts/asc_ios.py profiles --refresh

ios-archive: ios-gen ios-profiles
	@rm -rf "$(IOS_ARCHIVE)"
	@mkdir -p "$(IOS_BUILD_DIR)"
	@xcodebuild -project ios/Chime.xcodeproj -scheme Chime \
		-configuration Release -destination 'generic/platform=iOS' \
		-derivedDataPath "$(IOS_BUILD_DIR)/derived" -archivePath "$(IOS_ARCHIVE)" \
		CURRENT_PROJECT_VERSION="$(IOS_BUILD_NUMBER)" archive

ios-export-ipa: ios-archive
	@rm -rf "$(IOS_EXPORT_DIR)"
	@xcodebuild -exportArchive -archivePath "$(IOS_ARCHIVE)" \
		-exportOptionsPlist ios/ExportOptions-TestFlight.plist \
		-exportPath "$(IOS_EXPORT_DIR)"

ios-testflight: ios-export-ipa
	$(call with-asc-key,API_PRIVATE_KEYS_DIR="$$dir" xcrun altool --upload-app \
		-f "$(IOS_EXPORT_DIR)/Chime.ipa" -t ios --apiKey "$$key_id" --apiIssuer "$$issuer")
	@echo "Uploaded Chime iOS build $(IOS_BUILD_NUMBER) to TestFlight!"

ios-builds:
	@ASC_KEYCHAIN_SERVICE="$(ASC_KEYCHAIN_SERVICE)" python3 -I ios/Scripts/asc_ios.py builds

ios-install: ios-gen
	@test -n "$(IOS_DEVICE)" || { echo "Set IOS_DEVICE=<UDID> (run 'xcrun devicectl list devices')"; exit 1; }
	@xcodebuild -project ios/Chime.xcodeproj -scheme Chime \
		-configuration Debug -destination 'generic/platform=iOS' \
		-derivedDataPath "$(IOS_BUILD_DIR)/device" -allowProvisioningUpdates build
	@xcrun devicectl device install app --device "$(IOS_DEVICE)" "$(IOS_BUILD_DIR)/device/Build/Products/Debug-iphoneos/Chime.app"

paper:
	@typst compile paper/chime-paper.typ paper/chime-paper.pdf
	@cp paper/chime-paper.pdf site/chime-paper.pdf
	@echo "Compiled paper/chime-paper.pdf and copied to site/chime-paper.pdf"

paper-arxiv: paper
	@printf '#import "figures.typ": fig-architecture\n#set page(width: 7.1in, height: auto, margin: 2pt)\n#set text(font: ("New Computer Modern", "Noto Serif CJK SC", "Songti SC"), size: 9.4pt)\n#fig-architecture()\n' > paper/_export_fig1.typ
	@printf '#import "figures.typ": fig-scaling-and-transfer\n#set page(width: 7.1in, height: auto, margin: 2pt)\n#set text(font: ("New Computer Modern", "Noto Serif CJK SC", "Songti SC"), size: 9.4pt)\n#fig-scaling-and-transfer()\n' > paper/_export_fig2.typ
	@printf '#import "figures.typ": fig-qat-and-heads\n#set page(width: 7.1in, height: auto, margin: 2pt)\n#set text(font: ("New Computer Modern", "Noto Serif CJK SC", "Songti SC"), size: 9.4pt)\n#fig-qat-and-heads()\n' > paper/_export_fig3.typ
	@printf '#import "figures.typ": fig-evolution-and-pareto\n#set page(width: 7.1in, height: auto, margin: 2pt)\n#set text(font: ("New Computer Modern", "Noto Serif CJK SC", "Songti SC"), size: 9.4pt)\n#fig-evolution-and-pareto()\n' > paper/_export_fig4.typ
	@printf '#import "figures.typ": fig-voice-deliver\n#set page(width: 7.1in, height: auto, margin: 2pt)\n#set text(font: ("New Computer Modern", "Noto Serif CJK SC", "Songti SC"), size: 9.4pt)\n#fig-voice-deliver()\n' > paper/_export_fig5.typ
	@typst compile paper/_export_fig1.typ paper/arxiv/fig1_architecture.pdf
	@typst compile paper/_export_fig2.typ paper/arxiv/fig2_scaling.pdf
	@typst compile paper/_export_fig3.typ paper/arxiv/fig3_qat_heads.pdf
	@typst compile paper/_export_fig4.typ paper/arxiv/fig4_evolution.pdf
	@typst compile paper/_export_fig5.typ paper/arxiv/fig5_voice_deliver.pdf
	@rm -f paper/_export_fig1.typ paper/_export_fig2.typ paper/_export_fig3.typ paper/_export_fig4.typ paper/_export_fig5.typ
	@cd paper/arxiv && COPYFILE_DISABLE=1 tar -czf chime-arxiv-source.tar.gz 00README.json main.tex main.bbl fig1_architecture.pdf fig2_scaling.pdf fig3_qat_heads.pdf fig4_evolution.pdf fig5_voice_deliver.pdf
	@echo "Packaged paper/arxiv/chime-arxiv-source.tar.gz"

homebrew-cask:
	@python3 tools/generate_homebrew_cask.py
	@echo "Generated packaging/homebrew/Casks/chime.rb"

# Portable unit suites, which need neither MLX nor Xcode and run on any host (macOS, Linux x86_64 and
# arm64). First the shared logic with no backend at all (RefBackend and mock devices), then everything
# with the candle engines selected. Suites that need golden fixtures or real model packs skip cleanly
# unless their CHIME_* variables point at them (CHIME_GOLDEN_DIR, CHIME_MODELS, CHIME_REAL_MODEL_DIR, ...).
test-portable:
	@cargo test -p chime-nn -p chime-neural -p chime-voice -p chime-rewrite --no-default-features --lib
	@cargo test --no-fail-fast $(CANDLE_WORKSPACE) --features $(CANDLE_ENGINE_FEATURES) --lib

# Dependency-graph guard: no mlx-rs in candle graphs, no Apple-only crates on Linux (20 rows, no compilation).
graph-guard:
	@tools/ci/graph-guard.sh

# Type-check and clippy the whole workspace for x86_64 and aarch64 Linux from any host (no Linux machine
# needed). See tools/ci/linux-check.sh for the toolchain this needs.
linux-check:
	@tools/ci/linux-check.sh

# `make BACKEND=candle <target>`: is the candle fork consumed? (tools/ci/fork-config.sh --check)
.PHONY: candle-fork-check
candle-fork-check:
	@tools/ci/fork-config.sh --check

clean:
	@cargo clean
	@rm -rf "$(DIST_DIR)" macos/.build
