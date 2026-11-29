#!/usr/bin/env python3
"""Read-only Phase 3 audit of server/ git cleanliness, Mocha 607-test suite, and client/dist/ bundle."""
from __future__ import annotations
import hashlib
import json
import os
import pathlib
import subprocess

ROOT = pathlib.Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124")
SERVER_DIR = ROOT / "server"
VERIF_DIR = ROOT / "verification"


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_cmd(cmd, cwd=None):
    env = dict(os.environ)
    env["PATH"] = f"{ROOT / 'env/bin'}:/opt/homebrew/bin:/usr/bin:/bin:" + env.get("PATH", "")
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=180)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def main():
    report = {}

    rc_b, branch, _ = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=SERVER_DIR)
    rc_h, head_sha, _ = run_cmd(["git", "rev-parse", "HEAD"], cwd=SERVER_DIR)
    rc_s, status_out, _ = run_cmd(["git", "status", "--porcelain"], cwd=SERVER_DIR)

    ext_symlinks = []
    for p in SERVER_DIR.rglob("*"):
        if p.is_symlink():
            target = os.readlink(p)
            abs_t = (p.parent / target).resolve() if not os.path.isabs(target) else pathlib.Path(target)
            if not str(abs_t).startswith(str(SERVER_DIR)):
                ext_symlinks.append((str(p.relative_to(SERVER_DIR)), str(target)))

    report["git"] = {
        "branch": branch,
        "headSha": head_sha,
        "clean": (rc_s == 0 and status_out == ""),
        "statusPorcelain": status_out,
        "externalSymlinks": ext_symlinks,
    }
    print("[Server Git]", report["git"])

    # Run read-only mocha suite against compiled dist-server/test (does not overwrite dist-server while :58956 runs)
    node_bin = str(ROOT / "env/bin/node")
    rc_m, out_m, err_m = run_cmd([node_bin, "./test/run-mocha.cjs", "dist-server/test"], cwd=SERVER_DIR)
    passing_line = next((ln.strip() for ln in reversed(out_m.splitlines()) if "passing (" in ln), "")
    failing_lines = [ln.strip() for ln in out_m.splitlines() if "failing" in ln]
    report["mochaSuite"] = {
        "exitCode": rc_m,
        "passingLine": passing_line,
        "failingLines": failing_lines,
    }
    print("[Server Mocha]", report["mochaSuite"])

    # Scan server/client/dist/ for Phase 3 redesigned UI markers & 0 stale path leaks
    dist_dir = SERVER_DIR / "client/dist"
    assert dist_dir.is_dir(), f"Missing {dist_dir}"
    dist_files = [p for p in dist_dir.rglob("*") if p.is_file()]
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
        "showEditModalOnTab",
    ]
    found_markers = {m: False for m in phase3_markers}
    stale_leaks = []
    for p in dist_files:
        if p.suffix in (".js", ".html", ".json", ".css"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in ("recognition-final-20261012", "implementation-20261006", "Codex/2026-10-06"):
                if bad in txt:
                    stale_leaks.append((str(p.relative_to(dist_dir)), bad))
            for m in phase3_markers:
                if m in txt:
                    found_markers[m] = True

    _, status_after, _ = run_cmd(["git", "status", "--porcelain"], cwd=SERVER_DIR)
    report["clientDist"] = {
        "fileCount": len(dist_files),
        "staleWorktreeLeaks": stale_leaks,
        "phase3MarkersCompiled": found_markers,
        "allPhase3MarkersPresent": all(found_markers.values()),
        "gitCleanAfterMocha": status_after == "",
    }
    print("[Server Client Dist]", json.dumps(report["clientDist"], indent=2, ensure_ascii=False))

    (VERIF_DIR / "phase3_server_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    assert report["git"]["clean"] and len(ext_symlinks) == 0
    assert rc_m == 0 and "607 passing" in passing_line and len(failing_lines) == 0
    assert len(stale_leaks) == 0 and all(found_markers.values()) and status_after == ""
    print("ALL PHASE 3 SERVER CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
