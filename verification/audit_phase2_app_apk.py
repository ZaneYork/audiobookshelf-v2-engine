#!/usr/bin/env python3
"""Independent Phase 2 Audit of App Repository, 3-Platform BoundaryPolicy, and APK Signing & Assets."""
from __future__ import annotations
import hashlib
import json
import os
import pathlib
import subprocess
import zipfile

ROOT = pathlib.Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124")
APP_DIR = ROOT / "app"
VERIF_DIR = ROOT / "verification"
APK_V2 = pathlib.Path("/Users/apple/Documents/abk/artifacts/audiobookshelf/recognition-v2-20261124-debug.apk")
APK_V1 = pathlib.Path("/Users/apple/Documents/abk/artifacts/audiobookshelf/recognition-final-20261012-debug.apk")
APKSIGNER = "/opt/homebrew/share/android-commandlinetools/build-tools/35.0.0/apksigner"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: pathlib.Path) -> str:
    return sha256_bytes(p.read_bytes())


JAVA_HOME = "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"
ANDROID_HOME = "/opt/homebrew/share/android-commandlinetools"


def run_cmd(cmd, cwd=None):
    env = dict(os.environ)
    env["JAVA_HOME"] = JAVA_HOME
    env["ANDROID_HOME"] = ANDROID_HOME
    env["PATH"] = f"{JAVA_HOME}/bin:{ROOT / 'env/bin'}:/opt/homebrew/bin:/usr/bin:/bin:" + env.get("PATH", "")
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=180)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def main():
    report = {}

    # 1. Git branch, commit, cleanliness, and symlink check
    rc_b, branch, _ = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=APP_DIR)
    rc_h, head_sha, _ = run_cmd(["git", "rev-parse", "HEAD"], cwd=APP_DIR)
    rc_s, status_out, _ = run_cmd(["git", "status", "--porcelain"], cwd=APP_DIR)

    ext_symlinks = []
    for p in APP_DIR.rglob("*"):
        if p.is_symlink():
            target = os.readlink(p)
            abs_t = (p.parent / target).resolve() if not os.path.isabs(target) else pathlib.Path(target)
            if not str(abs_t).startswith(str(APP_DIR)):
                ext_symlinks.append((str(p.relative_to(APP_DIR)), str(target)))

    report["git"] = {
        "branch": branch,
        "headSha": head_sha,
        "clean": (rc_s == 0 and status_out == ""),
        "statusPorcelain": status_out,
        "externalSymlinks": ext_symlinks,
    }
    print("[App Git]", report["git"])

    # 2. Run JS, Swift, and Kotlin BoundaryPolicy conformance tests
    node_bin = str(ROOT / "env/bin/node")
    rc_js, out_js, err_js = run_cmd([node_bin, "tests/boundaryPolicy.test.mjs"], cwd=APP_DIR)
    print("[JS Test]", rc_js, out_js)

    swift_bin = VERIF_DIR / "swift_bp_runner"
    rc_sc, out_sc, err_sc = run_cmd(
        [
            "/usr/bin/swiftc",
            str(APP_DIR / "ios/App/Shared/player/BoundaryPolicy.swift"),
            str(APP_DIR / "tests/boundaryPolicySwiftTest.swift"),
            "-o",
            str(swift_bin),
        ]
    )
    assert rc_sc == 0, f"swiftc failed: {err_sc}"
    rc_sw, out_sw, err_sw = run_cmd([str(swift_bin), str(APP_DIR / "tests/boundary-vectors.json")])
    if swift_bin.exists():
        swift_bin.unlink()
    print("[Swift Test]", rc_sw, out_sw)

    rc_kt, out_kt, err_kt = run_cmd(["./gradlew", ":app:testDebugUnitTest", "--rerun-tasks", "--offline"], cwd=APP_DIR / "android")
    # Re-check git status after gradlew
    _, status_after_kt, _ = run_cmd(["git", "status", "--porcelain"], cwd=APP_DIR)
    print("[Kotlin Test]", rc_kt, "gitCleanAfterGradle=", (status_after_kt == ""))

    report["crossPlatformTests"] = {
        "js": {"exitCode": rc_js, "output": out_js},
        "swift": {"exitCode": rc_sw, "output": out_sw},
        "kotlin": {"exitCode": rc_kt, "gitCleanAfterRun": status_after_kt == ""},
    }

    # 3. APK hash, apksigner verification, keystore match, and v1 expired-key provenance
    assert APK_V2.is_file(), f"Missing APK: {APK_V2}"
    apk_sha = sha256_file(APK_V2)
    apk_size = APK_V2.stat().st_size

    rc_as2, out_as2, err_as2 = run_cmd([APKSIGNER, "verify", "--verbose", "--print-certs", str(APK_V2)])
    rc_as1, out_as1, err_as1 = run_cmd([APKSIGNER, "verify", "--verbose", "--print-certs", str(APK_V1)])
    rc_ks, out_ks, err_ks = run_cmd(
        ["/usr/bin/keytool", "-list", "-v", "-keystore", os.path.expanduser("~/.android/debug.keystore"), "-storepass", "android"]
    )

    # Check provenance files in repo
    chk_md = pathlib.Path("/Users/apple/Documents/abk/research/05-implementation-checkpoint.md")
    chk_has_validity7 = ("-validity 7" in chk_md.read_text(errors="ignore")) if chk_md.is_file() else False
    broken_symlink = pathlib.Path("/Users/apple/Documents/abk/worktrees/recognition-final-20261012/tooling")
    codex_deleted = broken_symlink.is_symlink() and not broken_symlink.exists()

    report["apkSigning"] = {
        "apkPath": str(APK_V2),
        "apkBytes": apk_size,
        "apkSha256": apk_sha,
        "apksignerExitCode": rc_as2,
        "apksignerOutput": out_as2,
        "matchesPersistentUserDebugKeystore": ("6bdf20457a76f00d970086290a2d866e9e632339d72ed7da1ae9940893db8bab" in out_as2.lower() and "6b:df:20:45" in out_ks.lower()),
        "v1EphemeralKeystoreProvenanceVerified": {
            "v1CertSha256InApk": "5673c70014b1e378d900d1fc5c1e6596d19ff268f172ce17e1c90cc6ddcfbc3a" in out_as1.lower(),
            "researchDocConfirms7DayValidity": chk_has_validity7,
            "codexToolingSymlinkTargetDeleted": codex_deleted,
        },
    }
    print("[APK Signing]", json.dumps(report["apkSigning"], indent=2))

    # 4. Verify bundled APK web assets match app/dist/ byte-for-byte + 0 stale path leaks + v2 i18n present
    dist_dir = APP_DIR / "dist"
    dist_hashes = {}
    for p in dist_dir.rglob("*"):
        if p.is_file() and p.name != ".nojekyll":
            rel = p.relative_to(dist_dir).as_posix()
            dist_hashes[rel] = sha256_file(p)

    apk_public_hashes = {}
    stale_leaks = []
    has_v2_i18n = False
    has_native_bp_in_dex = False
    with zipfile.ZipFile(APK_V2, "r") as zf:
        for name in zf.namelist():
            if name.startswith("classes") and name.endswith(".dex"):
                dex_bytes = zf.read(name)
                if b"Lcom/audiobookshelf/app/player/BoundaryPolicy;" in dex_bytes and b"COALESCE_EPSILON" in dex_bytes:
                    has_native_bp_in_dex = True
            if name.startswith("assets/public/") and not name.endswith("/"):
                rel = name[len("assets/public/"):]
                data = zf.read(name)
                apk_public_hashes[rel] = sha256_bytes(data)
                if rel.endswith((".js", ".html", ".json", ".css")):
                    txt = data.decode("utf-8", errors="ignore")
                    for bad in ("recognition-final-20261012", "implementation-20261006", "Codex/2026-10-06"):
                        if bad in txt:
                            stale_leaks.append((rel, bad))
                    if "BoundaryRuleReason_bgm-envelope-start" in txt:
                        has_v2_i18n = True

    mismatched_dist = [
        k for k, h in dist_hashes.items() if apk_public_hashes.get(k) != h
    ]
    extra_apk_only = sorted(set(apk_public_hashes.keys()) - set(dist_hashes.keys()))

    # 5. Check adb / emulator status
    adb_candidates = [
        "/opt/homebrew/share/android-commandlinetools/platform-tools/adb",
        "/opt/homebrew/bin/adb",
    ]
    adb_bin = next((p for p in adb_candidates if os.path.exists(p)), None)
    adb_devices_out = None
    if adb_bin:
        _, adb_devices_out, _ = run_cmd([adb_bin, "devices"])

    report["apkBundledWebAssets"] = {
        "distAssetCount": len(dist_hashes),
        "apkPublicAssetCount": len(apk_public_hashes),
        "mismatchedAgainstDist": mismatched_dist,
        "capacitorRuntimeExtrasOnly": extra_apk_only,
        "staleWorktreeLeaks": stale_leaks,
        "v2TranslationsCompiledInBundle": has_v2_i18n,
        "nativeBoundaryPolicyInDex": has_native_bp_in_dex,
        "adbBinary": adb_bin,
        "adbDevicesOutput": adb_devices_out,
    }
    print("[APK Bundled Assets]", json.dumps(report["apkBundledWebAssets"], indent=2))

    (VERIF_DIR / "phase2_app_apk_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    assert report["git"]["clean"] and len(ext_symlinks) == 0
    assert rc_js == 0 and rc_sw == 0 and rc_kt == 0 and status_after_kt == ""
    assert rc_as2 == 0 and report["apkSigning"]["matchesPersistentUserDebugKeystore"]
    assert len(mismatched_dist) == 0 and len(stale_leaks) == 0 and has_v2_i18n and has_native_bp_in_dex
    print("ALL APP & APK CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
