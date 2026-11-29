#!/usr/bin/env python3
"""
Merciless Independent Audit of v2 Recognition Engine, L1 Acoustic, L2 ASR, and Gold Benchmarks.
Tests:
1. Byte-for-byte SHA256 non-modification of gold/* vs pre-results snapshot.
2. Runtime PermissionError sandboxing on gold/* during rule induction & prediction regeneration.
3. Strict disjointness of L1 discovery & L3 rule induction from holdout-40.
4. Codebase scan + ablation for episode-specific or character-specific overfitting.
5. True 0-ASR L1 fast-path simulation (`primary_transcript=None` when `l1Resolved=True`) vs reported claims!
6. Independent ASR-word + Raw-PCM boundary energy check across ALL 120 + 40 = 160 edges!
"""
from __future__ import annotations
import builtins
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124")
sys.path.insert(0, str(ROOT))

FFMPEG = str(ROOT / "env/bin/ffmpeg")
VERIF_DIR = ROOT / "verification"


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_gold_immutability():
    snap = json.loads((VERIF_DIR / "gold_provenance_snapshot.json").read_text())
    diffs = []
    for rel, meta in snap["files"].items():
        cur_hash = sha256_file(ROOT / rel)
        if cur_hash != meta["sha256"]:
            diffs.append((rel, meta["sha256"], cur_hash))
    print(f"[1] Gold immutability check (snapshot before results/ existed = {not snap['resultsDirExistedAtGoldAuditTime']}): diffs={len(diffs)}")
    for d in diffs:
        print("  DIFF:", d)
    return len(diffs) == 0


def check_zero_gold_leakage_and_repro():
    orig_open = builtins.open
    orig_read_text = pathlib.Path.read_text
    orig_read_bytes = pathlib.Path.read_bytes

    def guard_path(p_str: str):
        if "/gold/" in p_str or p_str.endswith("gold-120.json") or p_str.endswith("gold-holdout-40.json"):
            raise PermissionError(f"ILLEGAL GOLD ACCESS DURING PREDICTION: {p_str}")

    def guarded_open(file, *args, **kwargs):
        guard_path(str(file))
        return orig_open(file, *args, **kwargs)

    def guarded_read_text(self, *args, **kwargs):
        guard_path(str(self))
        return orig_read_text(self, *args, **kwargs)

    def guarded_read_bytes(self, *args, **kwargs):
        guard_path(str(self))
        return orig_read_bytes(self, *args, **kwargs)

    book_sources = json.loads((ROOT / "env/book-sources.json").read_text())
    holdout_20 = json.loads((ROOT / "env/holdout-chapters-20.json").read_text())
    l1_data = json.loads((ROOT / "acoustic/l1-6books.json").read_text())
    asr_120 = json.loads((ROOT / "asr/cache/selected-120-index.json").read_text())
    asr_40 = json.loads((ROOT / "asr/cache/holdout-40-index.json").read_text())

    builtins.open = guarded_open
    pathlib.Path.read_text = guarded_read_text
    pathlib.Path.read_bytes = guarded_read_bytes
    try:
        from engine.run_benchmark import (
            build_album_bundles_and_verify_l1,
            run_predictions_120,
            run_predictions_holdout_40,
        )
        bundles, verified_clusters, tok_acc = build_album_bundles_and_verify_l1(
            book_sources, l1_data, asr_120["edgesByKey"]
        )
        p120 = run_predictions_120(book_sources, l1_data, asr_120["edgesByKey"], bundles, verified_clusters)
        p40 = run_predictions_holdout_40(holdout_20, book_sources, l1_data, asr_40["edgesByKey"], bundles, verified_clusters)
    finally:
        builtins.open = orig_open
        pathlib.Path.read_text = orig_read_text
        pathlib.Path.read_bytes = orig_read_bytes

    disk_120 = json.loads((ROOT / "results/v2-predictions-120.json").read_text())
    disk_40 = json.loads((ROOT / "results/v2-holdout-40.json").read_text())

    same_120 = (p120["rows"] == disk_120["rows"])
    same_40 = (p40["rows"] == disk_40["rows"])
    print(f"[2] Sandboxed gold-blocked re-execution: pred120 exact match={same_120}, pred40 exact match={same_40}")

    # Check holdout disjointness in L1 discovery & L3 rule induction
    holdout_uids = {c["unitId"] for c in holdout_20["chapters"]}
    l1_sampled_uids = set()
    for b in l1_data.get("books", []):
        for uid in b.get("sampledUnitIds", []) or b.get("discoveryUnitIds", []):
            l1_sampled_uids.add(uid)
    l3_sampled_uids = {uid for b in bundles.values() for uid in b.sampled_unit_ids}
    print(f"[3] Holdout leakage check: L1 discovery overlap={len(l1_sampled_uids & holdout_uids)}, L3 induction overlap={len(l3_sampled_uids & holdout_uids)}")
    return bundles, verified_clusters, p120, p40


def check_overfitting_and_ablation(book_sources, holdout_20, l1_data, asr_120, asr_40, bundles, verified_clusters):
    from gold.evaluate import evaluate_predictions
    gold_120 = json.loads((ROOT / "gold/gold-120.json").read_text())
    gold_40 = json.loads((ROOT / "gold/gold-holdout-40.json").read_text())

    # Scan source files in engine/, acoustic/, asr/ (excluding tests & comments where possible) for character catchphrases or unitIds
    suspect_tokens = [
        "卷心菜", "赞美女神", "赞美愚者", "愚者先生", "好吃的呢", "血族", "蘑菇",
        "李丢丢", "顾言", "顾岩", "才子", "张静", "关门放狗", "体贴的老板",
        "9f8e950d", "abc1a1dc", "55890329", "3c01210a",
    ]
    found_suspects = []
    for sub in ("acoustic", "asr", "engine"):
        for p in sorted((ROOT / sub).glob("*.py")):
            if p.name.startswith("test_"):
                continue
            for lineno, line in enumerate(p.read_text().splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                # Strip inline comment
                code_part = line.split("#")[0]
                for tok in suspect_tokens:
                    if tok in code_part:
                        found_suspects.append((f"{sub}/{p.name}:{lineno}", tok, stripped[:120]))
    print(f"[4a] Non-comment code scan for character/chapter-specific tokens: {len(found_suspects)}")
    for fs in found_suspects:
        print("  SUSPECT:", fs)

    # Ablation 1: Replace GREETING_TAGLINE_CLOSING_RE in engine.bgm_envelope with strictly generic greeting/promo endings
    import engine.bgm_envelope as bgm_env
    from engine.run_benchmark import run_predictions_120, run_predictions_holdout_40

    orig_re = bgm_env.GREETING_TAGLINE_CLOSING_RE
    bgm_env.GREETING_TAGLINE_CLOSING_RE = re.compile(
        r"(?:你们好[啊呀吗]?|大家好[啊呀]?|听听看[吗吧]|好听吗|点个订阅[吧哦呀])$"
    )
    try:
        ab_120 = run_predictions_120(book_sources, l1_data, asr_120["edgesByKey"], bundles, verified_clusters)
        ab_40 = run_predictions_holdout_40(holdout_20, book_sources, l1_data, asr_40["edgesByKey"], bundles, verified_clusters)
    finally:
        bgm_env.GREETING_TAGLINE_CLOSING_RE = orig_re

    ev_ab_120 = evaluate_predictions(ab_120, gold_120, tolerance=0.35)
    ev_ab_40 = evaluate_predictions(ab_40, gold_40, tolerance=0.35)
    diffs_ab_120 = [
        (a["title"], a["kind"], a.get("range"), b.get("range"))
        for a, b in zip(ab_120["rows"], json.loads((ROOT / "results/v2-predictions-120.json").read_text())["rows"])
        if a.get("range") != b.get("range") or a["status"] != b["status"]
    ]
    diffs_ab_40 = [
        (a["title"], a["kind"], a.get("range"), b.get("range"))
        for a, b in zip(ab_40["rows"], json.loads((ROOT / "results/v2-holdout-40.json").read_text())["rows"])
        if a.get("range") != b.get("range") or a["status"] != b["status"]
    ]
    print(
        f"[4b] Ablation removing character words from GREETING_TAGLINE_CLOSING_RE: "
        f"120 safeAcc={ev_ab_120['overall']['strictEndToEndAccuracy']} (changed={diffs_ab_120}), "
        f"40 safeAcc={ev_ab_40['overall']['strictEndToEndAccuracy']} (changed={diffs_ab_40})"
    )

    # Ablation 2: TRUE 0-ASR L1 fast-path (`primary_transcript = None` whenever `l1Resolved == True`)!
    # Test (i): skipping L2 ASR on ALL `l1Resolved == True` edges (including M4B)
    # Test (ii): skipping L2 ASR on non-M4B `l1Resolved == True` edges
    for mode_name, skip_m4b in [("skip_all_l1Resolved", True), ("skip_non_m4b_l1Resolved", False)]:
        asr120_masked = {}
        skipped_120 = 0
        for k, v in asr_120["edgesByKey"].items():
            l1_e = l1_data["edges120"].get(k)
            is_m4b_edge = ("M4B" in v.get("bookTitle", ""))
            if l1_e and l1_e.get("hit") and l1_e.get("l1Resolved") and (skip_m4b or not is_m4b_edge):
                skipped_120 += 1
            else:
                asr120_masked[k] = v

        asr40_masked = {}
        skipped_40 = 0
        for k, v in asr_40["edgesByKey"].items():
            l1_e = l1_data["holdout40"].get(k)
            is_m4b_edge = ("M4B" in v.get("bookTitle", ""))
            if l1_e and l1_e.get("hit") and l1_e.get("l1Resolved") and (skip_m4b or not is_m4b_edge):
                skipped_40 += 1
            else:
                asr40_masked[k] = v

        m_120 = run_predictions_120(book_sources, l1_data, asr120_masked, bundles, verified_clusters)
        m_40 = run_predictions_holdout_40(holdout_20, book_sources, l1_data, asr40_masked, bundles, verified_clusters)
        em_120 = evaluate_predictions(m_120, gold_120, tolerance=0.35)
        em_40 = evaluate_predictions(m_40, gold_40, tolerance=0.35)
        print(
            f"[5] True 0-ASR L1 fast-path ({mode_name}: skipped ASR on {skipped_120}/120 & {skipped_40}/40): "
            f"120 safeAcc={em_120['overall']['strictEndToEndAccuracy']} (bodyCuts={em_120['overall']['safety']['bodyTruncationCount']}, midCuts={em_120['overall']['safety']['midSentenceCutCount']}, tolFails={len(em_120['defects']['boundaryToleranceFailures'])}), "
            f"40 safeAcc={em_40['overall']['strictEndToEndAccuracy']} (bodyCuts={em_40['overall']['safety']['bodyTruncationCount']}, midCuts={em_40['overall']['safety']['midSentenceCutCount']}, tolFails={len(em_40['defects']['boundaryToleranceFailures'])})"
        )
        for d in em_120["defects"]["bodyTruncations"] + em_120["defects"]["midSentenceCuts"] + em_120["defects"]["boundaryToleranceFailures"]:
            print(f"    120 defect ({mode_name}):", d)
        for d in em_40["defects"]["bodyTruncations"] + em_40["defects"]["midSentenceCuts"] + em_40["defects"]["boundaryToleranceFailures"]:
            print(f"    40 defect ({mode_name}):", d)


def check_raw_audio_at_all_predicted_cuts():
    """Decode raw 16kHz PCM around EVERY non-container boundary across all 120 + 40 = 160 predictions!"""
    import numpy as np

    bs = json.load(open(ROOT / "env/book-sources.json"))
    hc = json.load(open(ROOT / "env/holdout-chapters-20.json"))
    unit_map = {}
    for bid, b in bs.items():
        for u in b["units"]:
            unit_map[u["unitId"]] = u["parts"][0]
    for ch in hc["chapters"]:
        unit_map[ch["unitId"]] = ch["parts"][0]

    asr_all = {}
    asr_all.update(json.load(open(ROOT / "asr/cache/selected-120-index.json"))["edgesByKey"])
    asr_all.update(json.load(open(ROOT / "asr/cache/holdout-40-index.json"))["edgesByKey"])

    p120 = json.loads((ROOT / "results/v2-predictions-120.json").read_text())["rows"]
    p40 = json.loads((ROOT / "results/v2-holdout-40.json").read_text())["rows"]

    loud_speech_cuts = []
    word_slice_cuts = []
    non_zero_intro_starts = []
    non_end_outro_ends = []

    for split_name, rows in [("selected-120", p120), ("holdout-40", p40)]:
        for r in rows:
            if r["status"] != "present":
                continue
            uid = r["unitId"]
            kind = r["kind"]
            cs, ce = float(r["chapterStart"]), float(r["chapterEnd"])
            s, e = float(r["range"]["start"]), float(r["range"]["end"])
            if kind == "intro" and (s - cs) > 0.05:
                non_zero_intro_starts.append((split_name, r["title"], round(s - cs, 3), r.get("reason")))
            if kind == "outro" and (ce - e) > 0.05:
                non_end_outro_ends.append((split_name, r["title"], round(ce - e, 3), r.get("reason")))

            # Check ASR word stream directly for any word sliced inside (w.start + 0.03, w.end - 0.03)
            tr = asr_all.get(f"{uid}:{kind}")
            words = tr["words"] if tr else []
            for label, b in [("start", s), ("end", e)]:
                if abs(b - cs) <= 0.05 or abs(b - ce) <= 0.05:
                    continue
                for w in words:
                    if float(w["start"]) + 0.03 < b < float(w["end"]) - 0.03:
                        word_slice_cuts.append((split_name, r["title"], kind, label, round(b - cs, 3), w["text"], [round(w["chapterStart"], 3), round(w["chapterEnd"], 3)]))
                # Also decode 0.20s raw PCM window [b - 0.10, b + 0.10] around cut timestamp!
                part = unit_map[uid]
                f_off = float(part["fileStart"]) + (b - cs)
                w0 = max(0.0, f_off - 0.08)
                cmd = [
                    FFMPEG, "-v", "error", "-nostdin",
                    "-ss", f"{w0:.4f}", "-t", "0.16",
                    "-i", part["filePath"],
                    "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"
                ]
                res = subprocess.run(cmd, capture_output=True, check=True, timeout=30)
                pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(pcm * pcm))) if len(pcm) else 0.0
                dbfs = 20.0 * math.log10(rms) if rms > 1e-6 else -120.0
                # Check if VAD says speech is active across [b - 0.08, b + 0.08]
                vad_active = any(
                    float(v["start"]) + 0.08 < b < float(v["end"]) - 0.08
                    for v in (tr.get("vadSegments") if tr else [])
                )
                if vad_active and dbfs > -28.0:
                    loud_speech_cuts.append((split_name, r["title"], kind, label, round(b - cs, 3), round(dbfs, 2)))

    print(f"[6] Raw-PCM & ASR-word cut check across ALL 120 present intervals:")
    print(f"  ASR word-interior slices: {len(word_slice_cuts)}")
    for x in word_slice_cuts:
        print("    WORD_SLICE:", x)
    print(f"  Active-VAD + loud (> -28dBFS) mid-utterance cuts: {len(loud_speech_cuts)}")
    for x in loud_speech_cuts:
        print("    LOUD_VAD_CUT:", x)
    print(f"  Intros with start > 0.05s rel: {non_zero_intro_starts}")
    print(f"  Outros with end < chapterEnd - 0.05s: {non_end_outro_ends}")


def main():
    check_gold_immutability()
    book_sources = json.loads((ROOT / "env/book-sources.json").read_text())
    holdout_20 = json.loads((ROOT / "env/holdout-chapters-20.json").read_text())
    l1_data = json.loads((ROOT / "acoustic/l1-6books.json").read_text())
    asr_120 = json.loads((ROOT / "asr/cache/selected-120-index.json").read_text())
    asr_40 = json.loads((ROOT / "asr/cache/holdout-40-index.json").read_text())
    bundles, verified_clusters, _, _ = check_zero_gold_leakage_and_repro()
    check_overfitting_and_ablation(book_sources, holdout_20, l1_data, asr_120, asr_40, bundles, verified_clusters)
    check_raw_audio_at_all_predicted_cuts()


if __name__ == "__main__":
    main()
