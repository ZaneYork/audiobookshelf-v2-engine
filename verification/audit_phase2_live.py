#!/usr/bin/env python3
"""
Independent Live :58956 Service, Process Provenance, Pre-v2 Backup,
Secret-Safe `llm-config.json` Byte Identity (`cmp -s`), Metadata Slimming,
and 6-Book Gold-120 Scoring Verifier.
"""
from __future__ import annotations
import json
import os
import pathlib
import stat
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124")
sys.path.insert(0, str(ROOT))
VERIF_DIR = ROOT / "verification"
DEPLOY_DIR = ROOT / "deploy"
PRIVATE_ABS = pathlib.Path("/Users/apple/Documents/abk/private-formal-abs")
BOUNDARIES_DIR = PRIVATE_ABS / "metadata/boundaries"
BACKUP_DIR = DEPLOY_DIR / "pre-v2-backup"
JOBS_PATH = pathlib.Path("/Users/apple/Documents/abk/evidence/live-book-workflow-20261007/authorized-jobs.json")
ORIGIN = "http://127.0.0.1:58956/audiobookshelf"

from gold.evaluate import evaluate_predictions


def http_json(url: str, method: str = "GET", headers: dict | None = None, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, (json.loads(raw) if raw else None)


def main():
    report = {}

    # 1. Healthcheck & OS process provenance for port 58956
    with urllib.request.urlopen(ORIGIN + "/healthcheck", timeout=10) as hresp:
        health_status = hresp.status
    lsof_out = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-iTCP:58956", "-sTCP:LISTEN", "-Fp"],
        capture_output=True, text=True, check=True
    ).stdout.strip()
    pids = [line[1:] for line in lsof_out.splitlines() if line.startswith("p")]
    assert len(pids) >= 1, f"No listener found on :58956 ({lsof_out})"
    pid = int(pids[0])
    ps_cmd = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, check=True).stdout.strip()
    cwd_lsof = subprocess.run(["/usr/sbin/lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
    cwd_lines = [line[1:] for line in cwd_lsof.splitlines() if line.startswith("n")]
    proc_cwd = cwd_lines[0] if cwd_lines else ""

    svc_status = json.loads(
        subprocess.run([sys.executable, str(DEPLOY_DIR / "control-service.py"), "status"], capture_output=True, text=True, check=True).stdout
    )

    report["liveService"] = {
        "healthcheckStatus": health_status,
        "listenerPid": pid,
        "processCommand": ps_cmd,
        "processCwd": proc_cwd,
        "runningFromV2Worktree": ("v2-recon-20261124" in ps_cmd or "v2-recon-20261124" in proc_cwd),
        "controlServiceStatus": svc_status,
    }
    print("[1. Live :58956 Process]", json.dumps(report["liveService"], indent=2, ensure_ascii=False))

    # 2. Backup existence, permissions, and zero-exposure `cmp -s` byte-identity check on `llm-config.json`
    assert (BACKUP_DIR / "config").is_dir() and (BACKUP_DIR / "metadata").is_dir(), "Missing pre-v2-backup/{config,metadata}"
    backup_mode = oct(stat.S_IMODE(BACKUP_DIR.stat().st_mode))
    live_llm = BOUNDARIES_DIR / "llm-config.json"
    bak_llm = BACKUP_DIR / "metadata/boundaries/llm-config.json"
    pre_stat = json.loads((VERIF_DIR / "pre_phase2_llm_cfg_stat.json").read_text())
    cur_st = live_llm.stat()
    cmp_rc = subprocess.run(["/usr/bin/cmp", "-s", str(live_llm), str(bak_llm)]).returncode

    # Also verify all auto-user-* files match backup (confirming user preferences were restored cleanly!)
    auto_user_matches = {}
    for bak_au in sorted((BACKUP_DIR / "metadata/boundaries").glob("auto-user-*.json")):
        live_au = BOUNDARIES_DIR / bak_au.name
        auto_user_matches[bak_au.name] = (
            live_au.is_file() and subprocess.run(["/usr/bin/cmp", "-s", str(live_au), str(bak_au)]).returncode == 0
        )

    live_boundary_files = sorted(f for f in os.listdir(BOUNDARIES_DIR) if not f.endswith(".tmp"))
    report["backupAndMetadataSlimming"] = {
        "backupDir": str(BACKUP_DIR),
        "backupPermissions": backup_mode,
        "llmConfigPreserved": {
            "liveExists": live_llm.is_file(),
            "backupExists": bak_llm.is_file(),
            "cmpByteIdentical": (cmp_rc == 0),
            "sizeUnchangedVsPrePhase2": (cur_st.st_size == pre_stat["size"]),
            "inodeUnchangedVsPrePhase2": (cur_st.st_ino == pre_stat["ino"]),
            "secretReadOrLogged": False,
        },
        "userPreferencesIdenticalToPreUpgrade": auto_user_matches,
        "boundariesFileCountBefore": 4701,
        "boundariesFileCountAfter": len(live_boundary_files),
        "reductionPct": round(100.0 * (4701 - len(live_boundary_files)) / 4701, 2),
    }
    print("[2. Backup & Slimming]", json.dumps(report["backupAndMetadataSlimming"], indent=2, ensure_ascii=False))

    # 3. Independently query :58956 HTTP APIs for all 6 books and score against gold-120.json!
    _, login_res = http_json(
        ORIGIN + "/login",
        method="POST",
        headers={"Content-Type": "application/json"},
        body={"username": "abs-ui-editor", "password": "ABS-Local-20261007!"},
    )
    token = login_res["user"]["accessToken"]
    auth_hdr = {"Authorization": f"Bearer {token}"}

    jobs = json.loads(JOBS_PATH.read_text())
    pred_rows = []
    per_book_live = []

    for job in jobs:
        _, rev = http_json(f"{ORIGIN}/api/items/{job['id']}/boundaries?review=1", headers=auth_hdr)
        _, rules_res = http_json(f"{ORIGIN}/api/items/{job['id']}/boundary-rules", headers=auth_hdr)
        sel_set = set(job["unitIds"])
        sel_chaps = [c for c in rev["logicalChapters"] if c["unitId"] in sel_set]
        assert len(sel_chaps) == 10, f"Expected 10 selected chapters on {job['title']}, got {len(sel_chaps)}"

        b_present = b_none = b_unres = 0
        for c in sel_chaps:
            for kind in ("intro", "outro"):
                es = (c.get("edgeStates") or {}).get(kind) or {}
                st_val = es.get("status", "unresolved")
                segs = [
                    s for s in rev.get("segments", [])
                    if s.get("kind") == kind and s.get("reviewStatus") == "approved"
                    and (s.get("unitId") == c["unitId"] or s.get("chapterId") == c["id"] or (s["start"] >= c["start"] - 0.02 and s["end"] <= c["end"] + 0.02))
                ]
                segs.sort(key=lambda x: x["start"])
                seg = segs[0] if segs else None
                if st_val == "present":
                    assert seg is not None, f"Missing live segment on {job['title']} {c['title']} {kind}"
                    b_present += 1
                    pred_rows.append({
                        "bookId": job["id"],
                        "unitId": c["unitId"],
                        "chapterId": c["id"],
                        "kind": kind,
                        "status": "present",
                        "range": {"start": seg["start"], "end": seg["end"]},
                    })
                elif st_val == "none":
                    assert seg is None, f"Unexpected segment on none edge {job['title']} {c['title']} {kind}"
                    b_none += 1
                    pred_rows.append({
                        "bookId": job["id"],
                        "unitId": c["unitId"],
                        "chapterId": c["id"],
                        "kind": kind,
                        "status": "none",
                        "range": None,
                    })
                else:
                    b_unres += 1
                    pred_rows.append({
                        "bookId": job["id"],
                        "unitId": c["unitId"],
                        "chapterId": c["id"],
                        "kind": kind,
                        "status": st_val,
                        "range": None,
                    })

        per_book_live.append({
            "bookId": job["id"],
            "title": job["title"],
            "recognitionState": (rev.get("recognition") or {}).get("state"),
            "rulesCount": len(rules_res.get("rules") or []),
            "engineVersion": rules_res.get("engineVersion"),
            "present": b_present,
            "none": b_none,
            "unresolved": b_unres,
        })

    gold_120 = json.loads((ROOT / "gold/gold-120.json").read_text())
    live_eval = evaluate_predictions({"rows": pred_rows}, gold_120, tolerance=0.35)

    # Also check Playwright player coalesce artifact
    pw_check = json.loads((DEPLOY_DIR / "live-player-coalesce-check.json").read_text())

    report["live6BookAudit"] = {
        "perBook": per_book_live,
        "overall": live_eval["overall"],
        "m4bCoalescing": live_eval["m4bBoundaryCoalescing"],
        "playwrightPlayerCoalesceSummary": {
            k: pw_check.get(k) for k in pw_check.keys() if k != "books"
        },
    }
    print("[3. Live :58956 Gold-120 Overall]", json.dumps(live_eval["overall"], indent=2, ensure_ascii=False))
    print("[4. Playwright Check Keys]", json.dumps(report["live6BookAudit"]["playwrightPlayerCoalesceSummary"], indent=2, ensure_ascii=False)[:800])

    (VERIF_DIR / "phase2_live_58956_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    assert health_status == 200 and report["liveService"]["runningFromV2Worktree"]
    assert cmp_rc == 0 and cur_st.st_size == pre_stat["size"]
    assert all(auto_user_matches.values()), f"User auto preference changed: {auto_user_matches}"
    assert len(live_boundary_files) <= 60
    assert live_eval["overall"]["automaticCoverage"] == 1.0
    assert live_eval["overall"]["strictEndToEndAccuracy"] == 1.0
    assert live_eval["overall"]["safety"]["bodyTruncationCount"] == 0
    assert live_eval["overall"]["safety"]["chapterAnnouncementTruncationCount"] == 0
    assert live_eval["overall"]["safety"]["midSentenceCutCount"] == 0
    assert live_eval["overall"]["bgmEnvelope"]["outroTrailingLeftoverSeconds"] == 0.0
    print("ALL LIVE :58956 CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
