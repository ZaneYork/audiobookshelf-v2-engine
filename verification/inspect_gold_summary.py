#!/usr/bin/env python3
"""Independent structural, mathematical, and provenance check of gold-120 & gold-holdout-40."""
import hashlib
import json
import os
import pathlib
import subprocess

ROOT = pathlib.Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124")
GOLD_DIR = ROOT / "gold"
ENV_DIR = ROOT / "env"
VERIF_DIR = ROOT / "verification"


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def overlap(a, b) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def audit_gold_file(path: pathlib.Path, name: str):
    data = json.loads(path.read_text())
    edges = data["edges"]
    print(f"\n================ {name} ({len(edges)} edges) ================")
    issues = []
    by_book = {}
    for e in edges:
        by_book.setdefault(e["bookTitle"], []).append(e)
        cs, ce = e["chapterStart"], e["chapterEnd"]
        dur = round(ce - cs, 3)
        truth = e["truthStatus"]
        bz_list = e.get("protectedIntervals") or [e["bodyProtectedZone"]]
        ann = e.get("chapterAnnouncementSpan")
        if truth == "present":
            cr = e["coreRange"]
            if not (cs - 1e-3 <= cr[0] < cr[1] <= ce + 1e-3):
                issues.append(f"{e['title']} {e['kind']}: coreRange {cr} outside chapter [{cs}, {ce}]")
            for bz in bz_list:
                ov = overlap(cr, bz)
                if ov > 0.005:
                    issues.append(f"{e['title']} {e['kind']}: coreRange overlaps protected {bz} by {ov:.3f}s")
            if ann and overlap(cr, ann) > 0.005:
                issues.append(f"{e['title']} {e['kind']}: coreRange overlaps announcement {ann}")
            if e.get("fullRange"):
                fr = e["fullRange"]
                if not (cs - 1e-3 <= fr[0] < fr[1] <= ce + 1e-3):
                    issues.append(f"{e['title']} {e['kind']}: fullRange {fr} outside chapter [{cs}, {ce}]")
                for bz in bz_list:
                    ov = overlap(fr, bz)
                    if ov > 0.005:
                        issues.append(f"{e['title']} {e['kind']}: fullRange overlaps protected {bz} by {ov:.3f}s")
                if ann and overlap(fr, ann) > 0.005:
                    issues.append(f"{e['title']} {e['kind']}: fullRange overlaps announcement {ann}")
                # Check coreRange inside fullRange
                if fr[0] > cr[0] + 0.01 or fr[1] < cr[1] - 0.01:
                    issues.append(f"{e['title']} {e['kind']}: coreRange {cr} not subset of fullRange {fr}")

    for bt, rows in by_book.items():
        print(f"\n--- {bt} ({len(rows)} edges) ---")
        for e in rows:
            dur = round(e["chapterEnd"] - e["chapterStart"], 2)
            cr = e.get("coreRangeRel")
            fr = e.get("fullRangeRel")
            bz = e.get("bodyProtectedZoneRel")
            ann = e.get("chapterAnnouncementSpanRel")
            print(
                f"  idx={e.get('chapterIndex')} | {e['title'][:28]:<28} | {e['kind']:<5} | "
                f"dur={dur:>7.2f}s | {e['truthStatus']:<7} | core={str(cr):<18} | full={str(fr):<18} | "
                f"ann={str(ann):<18} | body={str(bz)} | {(e.get('notes') or '')[:70]}"
            )
    print(f"\n[{name}] Mathematical invariant issues: {len(issues)}")
    for iss in issues:
        print("  ISSUE:", iss)
    return data, issues


def main():
    results_exists = (ROOT / "results").exists()
    snap = {
        "resultsDirExistedAtGoldAuditTime": results_exists,
        "files": {},
    }
    for rel in ["gold/gold-120.json", "gold/gold-holdout-40.json", "gold/evaluate.py", "gold/baseline-audit.json"]:
        p = ROOT / rel
        st = p.stat()
        snap["files"][rel] = {
            "sha256": sha256_file(p),
            "size": st.st_size,
            "mtime": st.st_mtime,
        }
    (VERIF_DIR / "gold_provenance_snapshot.json").write_text(json.dumps(snap, indent=2) + "\n")
    print("Saved gold provenance snapshot (results/ exists =", results_exists, ")")

    g120, iss120 = audit_gold_file(GOLD_DIR / "gold-120.json", "gold-120")
    gh40, issh40 = audit_gold_file(GOLD_DIR / "gold-holdout-40.json", "gold-holdout-40")

    u120 = {e["unitId"] for e in g120["edges"]}
    uh40 = {e["unitId"] for e in gh40["edges"]}
    c120 = {e["chapterId"] for e in g120["edges"]}
    ch40 = {e["chapterId"] for e in gh40["edges"]}
    print("\nDisjointness check:")
    print("  unitId overlap:", len(u120 & uh40))
    print("  chapterId overlap:", len(c120 & ch40))
    # Also check time range overlap per book
    spans120 = {}
    for e in g120["edges"]:
        spans120.setdefault(e["bookId"], set()).add((e["chapterStart"], e["chapterEnd"]))
    time_overlaps = 0
    for e in gh40["edges"]:
        for s0, e0 in spans120.get(e["bookId"], set()):
            if overlap((e["chapterStart"], e["chapterEnd"]), (s0, e0)) > 0.01:
                time_overlaps += 1
                print("  TIME OVERLAP:", e["bookTitle"], e["title"], (e["chapterStart"], e["chapterEnd"]), (s0, e0))
    print("  time range overlaps:", time_overlaps)


if __name__ == "__main__":
    main()
