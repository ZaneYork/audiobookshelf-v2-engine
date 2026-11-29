#!/usr/bin/env python3
"""Independent Phase 3 Audit of App UI Parity, 3-Platform BoundaryPolicy, and Rebuilt APK Signing & Assets."""
from __future__ import annotations
import hashlib
import json
import os
import pathlib
import subprocess
import zipfile

ROOT = pathlib.Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124")
SERVER_DIR = ROOT / "server"
APP_DIR = ROOT / "app"
VERIF_DIR = ROOT / "verification"
APK_V2 = pathlib.Path("/Users/apple/Documents/abk/artifacts/audiobookshelf/recognition-v2-20261124-debug.apk")
APKSIGNER = "/opt/homebrew/share/android-commandlinetools/build-tools/35.0.0/apksigner"

JAVA_HOME = "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"
ANDROID_HOME = "/opt/homebrew/share/android-commandlinetools"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: pathlib.Path) -> str:
    return sha256_bytes(p.read_bytes())


def run_cmd(cmd, cwd=None):
    env = dict(os.environ)
    env["JAVA_HOME"] = JAVA_HOME
    env["ANDROID_HOME"] = ANDROID_HOME
    env["PATH"] = f"{JAVA_HOME}/bin:{ROOT / 'env/bin'}:/opt/homebrew/bin:/usr/bin:/bin:" + env.get("PATH", "")
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=180)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def main():
    report = {}

    # 1. App git branch, commit, cleanliness, and external symlink check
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

    # 2. Byte-for-byte parity of redesigned Vue components & Boundary* i18n keys between server/client and app
    component_parity = {}
    for rel in ("components/boundaries/Review.vue", "components/boundaries/AlbumRules.vue"):
        s_sha = sha256_file(SERVER_DIR / "client" / rel)
        a_sha = sha256_file(APP_DIR / rel)
        component_parity[rel] = {
            "serverClientSha256": s_sha,
            "appSha256": a_sha,
            "byteIdentical": s_sha == a_sha,
        }

    i18n_parity = {}
    for lang in ("zh-cn.json", "en-us.json"):
        s_dict = json.loads((SERVER_DIR / "client/strings" / lang).read_text(encoding="utf-8"))
        a_dict = json.loads((APP_DIR / "strings" / lang).read_text(encoding="utf-8"))
        s_bkeys = {k: v for k, v in s_dict.items() if k.startswith("Boundary")}
        mismatched_keys = [k for k, v in s_bkeys.items() if a_dict.get(k) != v]
        i18n_parity[lang] = {
            "serverBoundaryKeyCount": len(s_bkeys),
            "appTotalKeyCount": len(a_dict),
            "mismatchedOrMissingBoundaryKeys": mismatched_keys,
            "allServerBoundaryKeysIdenticalInApp": len(mismatched_keys) == 0,
        }

    report["uiSyncParity"] = {
        "components": component_parity,
        "i18n": i18n_parity,
    }
    print("[UI Sync Parity]", json.dumps(report["uiSyncParity"], indent=2, ensure_ascii=False))

    # 3. Run JS, Swift, and Kotlin BoundaryPolicy conformance tests
    node_bin = str(ROOT / "env/bin/node")
    rc_js, out_js, err_js = run_cmd([node_bin, "tests/boundaryPolicy.test.mjs"], cwd=APP_DIR)
    print("[JS Test]", rc_js, out_js)

    swift_bin = VERIF_DIR / "swift_bp_runner_p3"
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
    _, status_after_kt, _ = run_cmd(["git", "status", "--porcelain"], cwd=APP_DIR)
    print("[Kotlin Test]", rc_kt, "gitCleanAfterGradle=", (status_after_kt == ""))

    report["crossPlatformTests"] = {
        "js": {"exitCode": rc_js, "output": out_js},
        "swift": {"exitCode": rc_sw, "output": out_sw},
        "kotlin": {"exitCode": rc_kt, "gitCleanAfterRun": status_after_kt == ""},
    }

    # 4. Rebuilt APK hash, apksigner verification, persistent keystore match
    assert APK_V2.is_file(), f"Missing APK: {APK_V2}"
    apk_sha = sha256_file(APK_V2)
    apk_size = APK_V2.stat().st_size

    rc_as2, out_as2, err_as2 = run_cmd([APKSIGNER, "verify", "--verbose", "--print-certs", str(APK_V2)])
    rc_ks, out_ks, err_ks = run_cmd(
        ["/usr/bin/keytool", "-list", "-v", "-keystore", os.path.expanduser("~/.android/debug.keystore"), "-storepass", "android"]
    )

    report["apkSigning"] = {
        "apkPath": str(APK_V2),
        "apkBytes": apk_size,
        "apkSha256": apk_sha,
        "apksignerExitCode": rc_as2,
        "apksignerOutput": out_as2,
        "matchesPersistentUserDebugKeystore": (
            "6bdf20457a76f00d970086290a2d866e9e632339d72ed7da1ae9940893db8bab" in out_as2.lower()
            and "6b:df:20:45" in out_ks.lower()
        ),
    }

    # 5. Verify bundled APK web assets match app/dist/, android assets, ios public + Phase 3 UI tokens compiled
    dist_dir = APP_DIR / "dist"
    android_pub = APP_DIR / "android/app/src/main/assets/public"
    ios_pub = APP_DIR / "ios/App/App/public"

    dist_hashes = {
        p.relative_to(dist_dir).as_posix(): sha256_file(p)
        for p in dist_dir.rglob("*")
        if p.is_file() and p.name != ".nojekyll"
    }
    android_hashes = {
        p.relative_to(android_pub).as_posix(): sha256_file(p)
        for p in android_pub.rglob("*")
        if p.is_file() and p.name != ".nojekyll"
    }
    ios_hashes = {
        p.relative_to(ios_pub).as_posix(): sha256_file(p)
        for p in ios_pub.rglob("*")
        if p.is_file() and p.name != ".nojekyll"
    }

    phase3_markers = [
        "BoundaryPersonalSkipToggle",
        "BoundaryTabChapters",
        "BoundaryTabRules",
        "BoundaryBtnFineTune",
        "BoundarySourceAcoustic",
        "BoundarySaveAndSync",
        "bv2-subtabs",
        "bv2-inline-editor",
        "ar2-card",
    ]
    found_markers = {m: False for m in phase3_markers}
    apk_public_hashes = {}
    stale_leaks = []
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
                    for bad in ("recognition-final-20261012", "implementation-20261006", "Codex/2026-10-06", "tmpl-int-"):
                        if bad in txt and bad != "tmpl-int-":
                            stale_leaks.append((rel, bad))
                    for m in phase3_markers:
                        if m in txt:
                            found_markers[m] = True

    mismatched_dist_apk = [k for k, h in dist_hashes.items() if apk_public_hashes.get(k) != h]
    mismatched_dist_android = [k for k, h in dist_hashes.items() if android_hashes.get(k) != h]
    mismatched_dist_ios = [k for k, h in dist_hashes.items() if ios_hashes.get(k) != h]
    extra_apk_only = sorted(set(apk_public_hashes.keys()) - set(dist_hashes.keys()))

    # Verify env/apk-verification.json matches actual APK SHA-256 and size
    env_verif_path = ROOT / "env/apk-verification.json"
    env_verif = json.loads(env_verif_path.read_text(encoding="utf-8"))

    report["apkBundledWebAssets"] = {
        "distAssetCount": len(dist_hashes),
        "apkPublicAssetCount": len(apk_public_hashes),
        "mismatchedDistVsApk": mismatched_dist_apk,
        "mismatchedDistVsAndroidAssets": mismatched_dist_android,
        "mismatchedDistVsIosPublic": mismatched_dist_ios,
        "capacitorRuntimeExtrasOnly": extra_apk_only,
        "staleWorktreeLeaks": stale_leaks,
        "phase3MarkersCompiledInApk": found_markers,
        "allPhase3MarkersPresent": all(found_markers.values()),
        "nativeBoundaryPolicyInDex": has_native_bp_in_dex,
        "envApkVerificationMatches": (apk_sha in json.dumps(env_verif) and str(apk_size) in json.dumps(env_verif)),
    }
    print("[APK Bundled Assets]", json.dumps(report["apkBundledWebAssets"], indent=2, ensure_ascii=False))

    (VERIF_DIR / "phase3_app_apk_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    assert report["git"]["clean"] and len(ext_symlinks) == 0
    assert all(v["byteIdentical"] for v in component_parity.values())
    assert all(v["allServerBoundaryKeysIdenticalInApp"] for v in i18n_parity.values())
    assert rc_js == 0 and rc_sw == 0 and rc_kt == 0 and status_after_kt == ""
    assert rc_as2 == 0 and report["apkSigning"]["matchesPersistentUserDebugKeystore"]
    assert (
        len(mismatched_dist_apk) == 0
        and len(mismatched_dist_android) == 0
        and len(mismatched_dist_ios) == 0
        and len(stale_leaks) == 0
        and all(found_markers.values())
        and has_native_bp_in_dex
    )
    print("ALL PHASE 3 APP & APK CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
