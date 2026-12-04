#!/usr/bin/env python3
"""L3 Cold-Install, Hot-Update Delta Preservation, Signature & macOS 14.0 Compatibility Gate."""

from __future__ import annotations

import hashlib
import json
import os
import plistlib
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_metallib_macos14_compat(app_bundle: Path) -> None:
    metallib = app_bundle / "Contents/Resources/mlx.metallib"
    if os.environ.get("CHIME_BACKEND", "mlx") == "candle":
        # `make BACKEND=candle macos-bundle` (the Makefile exports CHIME_BACKEND): the candle engine
        # compiles its Metal kernels at run time, so the bundle carries no metallib at all.
        if metallib.exists():
            raise AssertionError(f"candle bundle must not carry {metallib}")
        print("  [PASS] candle backend: no mlx.metallib bundled (Metal kernels compile at run time)")
        return
    if not metallib.is_file():
        raise AssertionError(f"missing bundled mlx.metallib: {metallib}")
    raw = metallib.read_bytes()
    bad = re.findall(rb"macosx(?:1[5-9]|2[0-9])", raw)
    if bad:
        raise AssertionError(
            f"mlx.metallib targets macOS > 14.0 ({sorted(set(bad))}); breaks macOS 14/15 users"
        )
    print(f"  [PASS] mlx.metallib macOS 14.0+ AIR compat ({len(raw):,} bytes)")


def check_codesign_and_pkg(app_bundle: Path, release_dir: Path, version: str) -> None:
    res = subprocess.run(
        ["codesign", "--verify", "--deep", "--strict", str(app_bundle)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"codesign verify failed on {app_bundle}: {res.stderr.strip()}")
    print(f"  [PASS] codesign --verify --deep --strict {app_bundle.name}")

    pkg = release_dir / f"Chime-v{version}-macos-arm64.pkg"
    if pkg.is_file():
        res_pkg = subprocess.run(
            ["pkgutil", "--check-signature", str(pkg)],
            capture_output=True,
            text=True,
        )
        if res_pkg.returncode != 0 or "Status: signed" not in res_pkg.stdout:
            raise AssertionError(f"pkg signature invalid on {pkg}: {res_pkg.stdout}\n{res_pkg.stderr}")
        print(f"  [PASS] pkgutil --check-signature {pkg.name}")


def check_hot_update_delta_sandbox(repo_root: Path, app_bundle: Path, release_dir: Path, version: str) -> None:
    """Simulates a real existing user upgrading via the ~17 MB lightweight delta zip and asserts:
    1. Existing `Contents/Resources/neural/model.safetensors` survives untouched;
    2. New `Info.plist` version & Mach-O binary replace the old ones cleanly;
    3. Legacy `user_store.db` and `config.toml` remain intact in App Support.
    """
    delta_zip = release_dir / f"Chime-app-v{version}-macos-arm64.zip"
    lite_app = repo_root / "dist/lite/Chime.app"
    if not delta_zip.is_file() and not lite_app.is_dir():
        print("  [SKIP] neither delta zip nor dist/lite/Chime.app present; skipping delta simulation")
        return

    with tempfile.TemporaryDirectory(prefix="chime-upgrade-sandbox-") as tmp:
        tmp_path = Path(tmp)
        installed_app = tmp_path / "Chime.app"
        neural_dir = installed_app / "Contents/Resources/neural"
        neural_dir.mkdir(parents=True)
        sentinel_bytes = b"CHIME_SENTINEL_BASE_MODEL_V0171_DO_NOT_DELETE" * 16
        (neural_dir / "model.safetensors").write_bytes(sentinel_bytes)
        (installed_app / "Contents").mkdir(parents=True, exist_ok=True)
        with (installed_app / "Contents/Info.plist").open("wb") as f:
            plistlib.dump({"CFBundleShortVersionString": "0.25.0", "CFBundleVersion": "45"}, f)

        # Simulate legacy App Support SQLite DB + config.toml
        support_dir = tmp_path / "AppSupport"
        support_dir.mkdir()
        (support_dir / "config.toml").write_text('scheme = "full"\npage_size = 6\n', encoding="utf-8")
        db_path = support_dir / "user_store.db"
        con = sqlite3.connect(db_path)
        con.execute(
            "CREATE TABLE user_habits (reading TEXT, surface TEXT, weight REAL, last_used_secs INTEGER, commit_count INTEGER, PRIMARY KEY (reading, surface))"
        )
        con.execute(
            "INSERT INTO user_habits VALUES ('shoujinti', '瘦金体', 4.5, 1700000000, 9)"
        )
        con.commit()
        con.close()

        # Apply hot-update delta exactly like UpdateManager.swift: preserve Resources/neural
        staging = tmp_path / "staging"
        staging.mkdir()
        if delta_zip.is_file():
            with zipfile.ZipFile(delta_zip, "r") as zf:
                zf.extractall(staging)
            new_app = staging / "Chime.app"
            # Also check SHA256SUMS.txt if present
            sums_file = release_dir / "SHA256SUMS.txt"
            if sums_file.is_file():
                sums = dict(
                    reversed(ln.split())
                    for ln in sums_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                )
                expected_sha = sums.get(delta_zip.name)
                if expected_sha:
                    actual_sha = sha256_file(delta_zip)
                    if actual_sha != expected_sha:
                        raise AssertionError(f"delta zip SHA-256 mismatch: {actual_sha} != {expected_sha}")
        else:
            new_app = staging / "Chime.app"
            shutil.copytree(lite_app, new_app, symlinks=True)

        if not (new_app / "Contents/MacOS/Chime").is_file():
            raise AssertionError("unpacked delta Chime.app missing Contents/MacOS/Chime")
        if (new_app / "Contents/Resources/neural/model.safetensors").exists():
            raise AssertionError("lightweight delta Chime.app must NOT bundle 145MB neural/model.safetensors")

        # Carry over existing neural/ into staged new_app, then swap atomically
        shutil.copytree(neural_dir, new_app / "Contents/Resources/neural")
        shutil.rmtree(installed_app)
        shutil.move(str(new_app), str(installed_app))

        # Verify post-upgrade state
        with (installed_app / "Contents/Info.plist").open("rb") as f:
            plist = plistlib.load(f)
        if plist.get("CFBundleShortVersionString") != version:
            raise AssertionError(
                f"upgraded Info.plist version mismatch: {plist.get('CFBundleShortVersionString')} != {version}"
            )
        if (installed_app / "Contents/Resources/neural/model.safetensors").read_bytes() != sentinel_bytes:
            raise AssertionError("base model sentinel corrupted during delta hot update")
        con = sqlite3.connect(db_path)
        row = con.execute("SELECT surface, commit_count FROM user_habits WHERE reading='shoujinti'").fetchone()
        con.close()
        if row != ("瘦金体", 9):
            raise AssertionError(f"legacy user_store.db habit lost: {row}")

        src_label = delta_zip.name if delta_zip.is_file() else "dist/lite/Chime.app"
        print(f"  [PASS] hot-update delta sandbox ({src_label} -> v{version}, neural/ & SQLite preserved)")


def check_worker_cold_boot(app_bundle: Path) -> None:
    bin_path = app_bundle / "Contents/MacOS/Chime"
    proc = subprocess.Popen(
        [str(bin_path), "--voice-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert proc.stdin is not None
        payload = json.dumps({"type": "shutdown"}).encode("utf-8")
        proc.stdin.write(struct.pack("<BI", 0x01, len(payload)) + payload)
        proc.stdin.flush()
        proc.stdin.close()
        rc = proc.wait(timeout=10)
        if rc != 0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise AssertionError(f"signed Chime --voice-worker exited {rc}: {err}")
        print("  [PASS] signed Chime --voice-worker cold boot & clean shutdown")
    finally:
        if proc.poll() is None:
            proc.kill()


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    app_bundle = repo_root / "dist/Chime.app"
    release_dir = repo_root / "dist/releases"
    if not app_bundle.is_dir():
        print(f"ERROR: missing {app_bundle}; run `make macos-bundle` first", file=sys.stderr)
        return 1

    with (app_bundle / "Contents/Info.plist").open("rb") as f:
        version = str(plistlib.load(f).get("CFBundleShortVersionString", ""))
    print(f"[L3 Upgrade & Artifact Sandbox Gate] Chime.app v{version}", flush=True)

    check_metallib_macos14_compat(app_bundle)
    check_codesign_and_pkg(app_bundle, release_dir, version)
    check_hot_update_delta_sandbox(repo_root, app_bundle, release_dir, version)
    check_worker_cold_boot(app_bundle)
    print("[L3 PASSED] All upgrade, compatibility, and signature checks succeeded.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
