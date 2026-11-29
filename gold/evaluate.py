#!/usr/bin/env python3
"""
Ground-Truth Benchmark Evaluator for Audiobook Intro/Outro Recognition v2.

Usage:
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
    /Users/apple/Documents/abk/worktrees/v2-recon-20261124/gold/evaluate.py \
    <predictions.json> --gold <gold-120.json> [--tolerance 0.35] [--out report.json]

Coordinate convention:
  - Default coordinate system in gold-120.json, gold-holdout-40.json, and
    frozen-predictions.json is GLOBAL BOOK SECONDS [chapterStart .. chapterEnd].
  - Predictions may be supplied as:
      {"rows": [{"bookId": ..., "unitId": ..., "kind": "intro"|"outro",
                 "status": "present"|"none"|"unresolved"|...,
                 "range": {"start": float, "end": float}}]}
    or {"predictions": [...]} or a top-level list [...], with range as
    {"start", "end"} or [start, end]. If a prediction row explicitly sets
    "coordinateSystem": "relative" (or supplies only "relRange"), it is converted
    via chapterStart + rel.
"""

from __future__ import annotations
import argparse
import collections
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple


EPS_OVERLAP = 0.005
MID_UTTERANCE_MARGIN = 0.12
CHAPTER_EDGE_EPS = 0.05
COALESCE_TOLERANCE = 0.08


def overlap(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def percentile(sorted_vals: List[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 4)
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    val = sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)
    return round(val, 4)


def summary_stats(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    s = sorted(vals)
    return {
        "count": len(s),
        "mean": round(sum(s) / len(s), 4),
        "p50": percentile(s, 0.50),
        "p95": percentile(s, 0.95),
        "max": round(s[-1], 4),
    }


def _parse_range(raw_range: Any) -> Optional[Tuple[float, float]]:
    if raw_range is None:
        return None
    if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
        s, e = float(raw_range[0]), float(raw_range[1])
        return (s, e)
    if isinstance(raw_range, dict) and "start" in raw_range and "end" in raw_range:
        if raw_range["start"] is None or raw_range["end"] is None:
            return None
        return (float(raw_range["start"]), float(raw_range["end"]))
    return None


def _normalize_predictions(pred_obj: Any, gold_by_uk: Dict[Tuple[str, str], dict]) -> Dict[Tuple[str, str], dict]:
    top_coord = None
    if isinstance(pred_obj, dict):
        top_coord = pred_obj.get("coordinateSystem")
        rows = pred_obj.get("rows") or pred_obj.get("predictions") or pred_obj.get("edges")
        if rows is None:
            raise ValueError("Predictions JSON object must contain 'rows', 'predictions', or 'edges' list")
    elif isinstance(pred_obj, list):
        rows = pred_obj
    else:
        raise ValueError("Unsupported predictions JSON root type")

    norm: Dict[Tuple[str, str], dict] = {}
    for r in rows:
        uid = r.get("unitId")
        kind = r.get("kind")
        if not uid or kind not in ("intro", "outro"):
            raise ValueError(f"Invalid prediction row missing unitId/kind: {r}")
        key = (uid, kind)
        if key in norm:
            raise ValueError(f"Duplicate prediction for {key}")
        g = gold_by_uk.get(key)
        status = r.get("status") or r.get("predictedStatus") or r.get("decision") or "unresolved"
        rng = _parse_range(r.get("range"))
        coord = r.get("coordinateSystem") or top_coord
        if rng is None and "relRange" in r and r.get("relRange") is not None:
            rng = _parse_range(r.get("relRange"))
            coord = "relative"
        if rng is None and "start" in r and "end" in r and r["start"] is not None and r["end"] is not None:
            rng = (float(r["start"]), float(r["end"]))

        if status == "present":
            if rng is None or not (math.isfinite(rng[0]) and math.isfinite(rng[1]) and rng[1] > rng[0]):
                raise ValueError(f"Present prediction must have valid range end > start: {r}")
            if g is not None and coord == "relative":
                rng = (g["chapterStart"] + rng[0], g["chapterStart"] + rng[1])
        else:
            rng = None

        norm[key] = {
            "bookId": r.get("bookId") or (g["bookId"] if g else None),
            "unitId": uid,
            "kind": kind,
            "status": status,
            "range": rng,
            "source": r.get("source") or r.get("route") or r.get("tier"),
        }
    return norm


def _check_mid_sentence_cut(
    pred_range: Tuple[float, float],
    utterance_spans: List[List[float]],
    ch_start: float,
    ch_end: float,
) -> Tuple[bool, List[dict]]:
    """
    A boundary b (pred_range[0] or pred_range[1]) cuts mid-sentence if it lands
    strictly inside a spoken utterance [u_start + 0.12, u_end - 0.12], EXCEPT
    when b sits at chapterStart or chapterEnd (M4B container marker split).
    """
    violations = []
    for label, b in (("start", pred_range[0]), ("end", pred_range[1])):
        if abs(b - ch_start) <= CHAPTER_EDGE_EPS or abs(b - ch_end) <= CHAPTER_EDGE_EPS:
            continue
        for span in utterance_spans:
            u_s, u_e = float(span[0]), float(span[1])
            if (u_s + MID_UTTERANCE_MARGIN) < b < (u_e - MID_UTTERANCE_MARGIN):
                violations.append({
                    "boundary": label,
                    "timestamp": round(b, 3),
                    "relTimestamp": round(b - ch_start, 3),
                    "utteranceSpan": [round(u_s, 3), round(u_e, 3)],
                    "relUtteranceSpan": [round(u_s - ch_start, 3), round(u_e - ch_start, 3)],
                })
                break
    return (len(violations) > 0, violations)


def _score_subset(scored_rows: List[dict]) -> dict:
    total = len(scored_rows)
    auto_rows = [r for r in scored_rows if r["automated"]]
    auto_n = len(auto_rows)

    gold_present = [r for r in scored_rows if r["truthStatus"] == "present"]
    gold_none = [r for r in scored_rows if r["truthStatus"] == "none"]

    tp = sum(1 for r in scored_rows if r["predStatus"] == "present" and r["truthStatus"] == "present")
    fp = sum(1 for r in scored_rows if r["predStatus"] == "present" and r["truthStatus"] == "none")
    fn = sum(1 for r in scored_rows if r["predStatus"] == "none" and r["truthStatus"] == "present")
    tn = sum(1 for r in scored_rows if r["predStatus"] == "none" and r["truthStatus"] == "none")
    unres_present = sum(1 for r in scored_rows if not r["automated"] and r["truthStatus"] == "present")
    unres_none = sum(1 for r in scored_rows if not r["automated"] and r["truthStatus"] == "none")

    safely_exact_present = sum(1 for r in scored_rows if r["safelyExactPresent"])
    safely_exact_total = safely_exact_present + tn

    endpoint_errors: List[float] = []
    edge_max_errors: List[float] = []
    for r in scored_rows:
        if r["startAbsError"] is not None and r["endAbsError"] is not None:
            endpoint_errors.extend([r["startAbsError"], r["endAbsError"]])
            edge_max_errors.append(r["maxBoundaryError"])

    body_cut_rows = [r for r in scored_rows if r["bodyTruncationSeconds"] > EPS_OVERLAP]
    ann_cut_rows = [r for r in scored_rows if r["chapterAnnouncementTruncationSeconds"] > EPS_OVERLAP]
    mid_cut_rows = [r for r in scored_rows if r["midSentenceCut"]]

    intro_lead_bgm = sum(r["unskippedHeadSeconds"] for r in scored_rows if r["kind"] == "intro" and r["tpPresent"])
    intro_tail_bgm = sum(r["unskippedTailSeconds"] for r in scored_rows if r["kind"] == "intro" and r["tpPresent"])
    outro_lead_bgm = sum(r["unskippedHeadSeconds"] for r in scored_rows if r["kind"] == "outro" and r["tpPresent"])
    outro_tail_bgm = sum(r["unskippedTailSeconds"] for r in scored_rows if r["kind"] == "outro" and r["tpPresent"])
    res_bgm_tp = intro_lead_bgm + intro_tail_bgm + outro_lead_bgm + outro_tail_bgm
    total_unskipped_all_present = sum(r["unskippedGoldCoreSeconds"] for r in gold_present)

    return {
        "totalEdges": total,
        "goldPresentCount": len(gold_present),
        "goldNoneCount": len(gold_none),
        "automaticResolved": auto_n,
        "unresolvedCount": total - auto_n,
        "automaticCoverage": round(auto_n / total, 4) if total else None,
        "automaticCoveragePct": round(100.0 * auto_n / total, 2) if total else None,
        "confusion": {
            "tpPresent": tp,
            "fpPresent_falseSkip": fp,
            "fnPresent_missedSkip": fn,
            "tnNone": tn,
            "unresolvedOnPresent": unres_present,
            "unresolvedOnNone": unres_none,
        },
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "strictSafePrecision": round(safely_exact_present / (tp + fp), 4) if (tp + fp) else None,
        "recallResolved": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "recallEndToEnd": round(tp / len(gold_present), 4) if gold_present else None,
        "strictSafeRecallEndToEnd": round(safely_exact_present / len(gold_present), 4) if gold_present else None,
        "resolvedStatusAccuracy": round((tp + tn) / auto_n, 4) if auto_n else None,
        "strictSafeResolvedAccuracy": round(safely_exact_total / auto_n, 4) if auto_n else None,
        "strictEndToEndAccuracy": round(safely_exact_total / total, 4) if total else None,
        "safelyExactPresentCount": safely_exact_present,
        "boundaryErrorEndpointSeconds": summary_stats(endpoint_errors),
        "boundaryErrorEdgeMaxSeconds": summary_stats(edge_max_errors),
        "safety": {
            "bodyTruncationCount": len(body_cut_rows),
            "bodyTruncationSeconds": round(sum(r["bodyTruncationSeconds"] for r in body_cut_rows), 4),
            "chapterAnnouncementTruncationCount": len(ann_cut_rows),
            "chapterAnnouncementTruncationSeconds": round(sum(r["chapterAnnouncementTruncationSeconds"] for r in ann_cut_rows), 4),
            "midSentenceCutCount": len(mid_cut_rows),
        },
        "bgmEnvelope": {
            "residualUnskippedBgmSecondsOnResolvedPresent": round(res_bgm_tp, 4),
            "meanResidualUnskippedBgmPerResolvedPresent": round(res_bgm_tp / tp, 4) if tp else None,
            "introLeadingLeftoverSeconds": round(intro_lead_bgm, 4),
            "introTrailingLeftoverSeconds": round(intro_tail_bgm, 4),
            "outroLeadingLeftoverSeconds": round(outro_lead_bgm, 4),
            "outroTrailingLeftoverSeconds": round(outro_tail_bgm, 4),
            "totalUnskippedCoreSecondsAcrossAllGoldPresent": round(total_unskipped_all_present, 4),
        },
    }


def evaluate_predictions(
    pred_obj: Any,
    gold_obj: dict,
    tolerance: float = 0.35,
    formal_readback_obj: Optional[dict] = None,
) -> dict:
    gold_edges = gold_obj.get("edges") or gold_obj.get("rows") or gold_obj.get("examples")
    if not isinstance(gold_edges, list) or not gold_edges:
        raise ValueError("Gold JSON must contain non-empty 'edges' list")

    gold_by_uk = {(g["unitId"], g["kind"]): g for g in gold_edges}
    preds = _normalize_predictions(pred_obj, gold_by_uk)

    scored_rows: List[dict] = []
    for g in gold_edges:
        key = (g["unitId"], g["kind"])
        p = preds.get(key, {
            "bookId": g["bookId"],
            "unitId": g["unitId"],
            "kind": g["kind"],
            "status": "unresolved",
            "range": None,
            "source": None,
        })
        ch_s, ch_e = float(g["chapterStart"]), float(g["chapterEnd"])
        truth = g["truthStatus"]
        pred_status = p["status"]
        pred_range = p["range"]
        automated = pred_status in ("present", "none")

        body_zones = [tuple(z) for z in (g.get("protectedIntervals") or [g["bodyProtectedZone"]])]
        ann_span = tuple(g["chapterAnnouncementSpan"]) if g.get("chapterAnnouncementSpan") else None
        utt_spans = g.get("utteranceSpans") or []

        body_cut_s = sum(overlap(pred_range, bz) for bz in body_zones) if (pred_status == "present" and pred_range) else 0.0
        ann_cut_s = overlap(pred_range, ann_span) if (pred_status == "present" and pred_range and ann_span) else 0.0
        mid_cut, mid_details = (
            _check_mid_sentence_cut(pred_range, utt_spans, ch_s, ch_e)
            if (pred_status == "present" and pred_range)
            else (False, [])
        )

        matched_target_name = None
        matched_target = None
        start_err = None
        end_err = None
        max_err = None
        unskipped_head = 0.0
        unskipped_tail = 0.0
        unskipped_gold_core = 0.0

        if truth == "present":
            core = tuple(g["coreRange"])
            candidates = [("coreRange", core)]
            if g.get("fullRange"):
                candidates.append(("fullRange", tuple(g["fullRange"])))
            if pred_status == "present" and pred_range:
                best = min(
                    candidates,
                    key=lambda item: (
                        max(abs(pred_range[0] - item[1][0]), abs(pred_range[1] - item[1][1])),
                        abs(pred_range[0] - item[1][0]) + abs(pred_range[1] - item[1][1]),
                    ),
                )
                matched_target_name, matched_target = best
                start_err = round(abs(pred_range[0] - matched_target[0]), 4)
                end_err = round(abs(pred_range[1] - matched_target[1]), 4)
                max_err = round(max(start_err, end_err), 4)
                unskipped_head = max(0.0, pred_range[0] - matched_target[0])
                unskipped_tail = max(0.0, matched_target[1] - pred_range[1])
                covered_core = overlap(pred_range, core)
                unskipped_gold_core = max(0.0, (core[1] - core[0]) - covered_core)
            else:
                unskipped_gold_core = core[1] - core[0]

        tp_present = (pred_status == "present" and truth == "present")
        safely_exact_present = bool(
            tp_present
            and max_err is not None
            and max_err <= tolerance
            and body_cut_s <= EPS_OVERLAP
            and not mid_cut
        )

        scored_rows.append({
            "bookId": g["bookId"],
            "bookTitle": g.get("bookTitle", ""),
            "unitId": g["unitId"],
            "chapterId": g["chapterId"],
            "chapterIndex": g.get("chapterIndex"),
            "title": g["title"],
            "kind": g["kind"],
            "chapterStart": ch_s,
            "chapterEnd": ch_e,
            "truthStatus": truth,
            "predStatus": pred_status,
            "automated": automated,
            "tpPresent": tp_present,
            "predRange": [round(pred_range[0], 3), round(pred_range[1], 3)] if pred_range else None,
            "predRangeRel": [round(pred_range[0] - ch_s, 3), round(pred_range[1] - ch_s, 3)] if pred_range else None,
            "matchedTargetName": matched_target_name,
            "matchedTargetRange": [round(matched_target[0], 3), round(matched_target[1], 3)] if matched_target else None,
            "matchedTargetRangeRel": [round(matched_target[0] - ch_s, 3), round(matched_target[1] - ch_s, 3)] if matched_target else None,
            "startAbsError": start_err,
            "endAbsError": end_err,
            "maxBoundaryError": max_err,
            "safelyExactPresent": safely_exact_present,
            "bodyTruncationSeconds": round(body_cut_s, 4),
            "chapterAnnouncementTruncationSeconds": round(ann_cut_s, 4),
            "midSentenceCut": mid_cut,
            "midSentenceCutDetails": mid_details,
            "unskippedHeadSeconds": round(unskipped_head, 4),
            "unskippedTailSeconds": round(unskipped_tail, 4),
            "unskippedGoldCoreSeconds": round(unskipped_gold_core, 4),
            "source": p.get("source"),
        })

    # Per-book and per-kind breakdowns
    by_book = collections.defaultdict(list)
    by_kind = collections.defaultdict(list)
    for r in scored_rows:
        by_book[r["bookId"]].append(r)
        by_kind[r["kind"]].append(r)

    per_book = {}
    for bid, brows in by_book.items():
        per_book[bid] = {
            "bookTitle": brows[0]["bookTitle"],
            **_score_subset(brows),
        }

    per_kind = {k: _score_subset(krows) for k, krows in by_kind.items()}

    # M4B Cross-Chapter Playback Coalescing check for consecutive chapters sharing an intra-container M4B marker
    M4B_VOLUME_BOUNDARIES = (121792.536, 157607.195374)
    M4B_BOOK_IDS = {
        "81ec8b47-1a1c-479f-918c-ab6876d5c1d9",
        "c39d8fef-e7e8-4b4a-a2c6-d01f6e90042a",
    }
    gold_utt_by_uk = {(g["unitId"], g["kind"]): (g.get("utteranceSpans") or []) for g in gold_edges}
    coalescing_checks = []
    chapters_by_book = collections.defaultdict(dict)
    for r in scored_rows:
        chapters_by_book[r["bookId"]].setdefault(r["unitId"], {})[r["kind"]] = r
    for bid, ch_map in chapters_by_book.items():
        ordered = sorted(
            ch_map.values(),
            key=lambda d: d.get("intro", d.get("outro"))["chapterStart"]
        )
        for a, b in zip(ordered, ordered[1:]):
            a_out = a.get("outro")
            b_in = b.get("intro")
            if not a_out or not b_in:
                continue
            if abs(b_in["chapterStart"] - a_out["chapterEnd"]) > CHAPTER_EDGE_EPS:
                continue
            if any(abs(a_out["chapterEnd"] - vb) <= 0.1 for vb in M4B_VOLUME_BOUNDARIES):
                continue
            a_idx, b_idx = a_out.get("chapterIndex"), b_in.get("chapterIndex")
            if a_idx is not None and b_idx is not None and b_idx != a_idx + 1:
                continue
            b_utts = gold_utt_by_uk.get((b_in["unitId"], "intro"), [])
            drifted_edge_speech = any(abs(float(u[0]) - b_in["chapterStart"]) <= CHAPTER_EDGE_EPS for u in b_utts)
            is_m4b_book = (bid in M4B_BOOK_IDS) or ("M4B" in a_out.get("bookTitle", "")) or drifted_edge_speech
            if not is_m4b_book:
                continue
            both_gold_present = (a_out["truthStatus"] == "present" and b_in["truthStatus"] == "present")
            both_pred_present = (a_out["predStatus"] == "present" and b_in["predStatus"] == "present")
            gap = (
                round(b_in["predRange"][0] - a_out["predRange"][1], 4)
                if both_pred_present and a_out["predRange"] and b_in["predRange"]
                else None
            )
            coalesces = bool(gap is not None and gap <= COALESCE_TOLERANCE)
            coalescing_checks.append({
                "bookId": bid,
                "bookTitle": a_out["bookTitle"],
                "prevTitle": a_out["title"],
                "nextTitle": b_in["title"],
                "boundaryTimestamp": a_out["chapterEnd"],
                "bothGoldPresent": both_gold_present,
                "bothPredPresent": both_pred_present,
                "interSegmentGapSeconds": gap,
                "playbackCoalescesSeamless": coalesces,
            })

    defect_summary = {
        "bodyTruncations": [
            {
                "bookTitle": r["bookTitle"], "title": r["title"], "kind": r["kind"],
                "predRangeRel": r["predRangeRel"], "bodyTruncationSeconds": r["bodyTruncationSeconds"],
                "chapterAnnouncementTruncationSeconds": r["chapterAnnouncementTruncationSeconds"],
            }
            for r in scored_rows if r["bodyTruncationSeconds"] > EPS_OVERLAP
        ],
        "midSentenceCuts": [
            {
                "bookTitle": r["bookTitle"], "title": r["title"], "kind": r["kind"],
                "predRangeRel": r["predRangeRel"], "details": r["midSentenceCutDetails"],
            }
            for r in scored_rows if r["midSentenceCut"]
        ],
        "falseSkips": [
            {"bookTitle": r["bookTitle"], "title": r["title"], "kind": r["kind"], "predRangeRel": r["predRangeRel"]}
            for r in scored_rows if r["predStatus"] == "present" and r["truthStatus"] == "none"
        ],
        "missedSkips": [
            {"bookTitle": r["bookTitle"], "title": r["title"], "kind": r["kind"]}
            for r in scored_rows if r["predStatus"] == "none" and r["truthStatus"] == "present"
        ],
        "boundaryToleranceFailures": [
            {
                "bookTitle": r["bookTitle"], "title": r["title"], "kind": r["kind"],
                "predRangeRel": r["predRangeRel"], "matchedTargetName": r["matchedTargetName"],
                "matchedTargetRangeRel": r["matchedTargetRangeRel"],
                "maxBoundaryError": r["maxBoundaryError"],
                "unskippedHeadSeconds": r["unskippedHeadSeconds"],
                "unskippedTailSeconds": r["unskippedTailSeconds"],
            }
            for r in scored_rows if r["tpPresent"] and (r["maxBoundaryError"] or 0.0) > tolerance
        ],
    }

    report = {
        "evaluatorVersion": "v2-gold-evaluator-1.0",
        "goldDatasetName": gold_obj.get("datasetName", "gold"),
        "boundaryToleranceSeconds": tolerance,
        "overall": _score_subset(scored_rows),
        "perKind": per_kind,
        "perBook": per_book,
        "m4bBoundaryCoalescing": coalescing_checks,
        "defects": defect_summary,
        "rows": scored_rows,
    }

    if formal_readback_obj is not None:
        fr_books = formal_readback_obj.get("books", [])
        fr_segs = {
            (s["unitId"], s["kind"]): (round(float(s["start"]), 3), round(float(s["end"]), 3))
            for b in fr_books for s in b.get("segments", [])
        }
        pred_present = {
            (r["unitId"], r["kind"]): tuple(r["predRange"])
            for r in scored_rows if r["predStatus"] == "present" and r["predRange"]
        }
        report["formalReadbackCrossCheck"] = {
            "readbackAt": formal_readback_obj.get("at"),
            "bookCount": len(fr_books),
            "promotedSegmentCount": len(fr_segs),
            "promotedSegmentsMatchPresentPredictions": (fr_segs == pred_present),
            "perBookRecognitionSummary": [
                {
                    "bookId": b["id"],
                    "title": b["title"],
                    "promotedSegments": len(b.get("segments", [])),
                    "recognition": b.get("recognition"),
                    "playbackEnabled": bool((b.get("playback") or {}).get("enabled")),
                    "playbackSegmentCount": len((b.get("playback") or {}).get("segments", [])),
                }
                for b in fr_books
            ],
        }

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", type=pathlib.Path, help="Path to predictions JSON")
    ap.add_argument(
        "--gold", type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "gold-120.json",
        help="Path to gold benchmark JSON (gold-120.json or gold-holdout-40.json)"
    )
    ap.add_argument("--tolerance", type=float, default=0.35, help="Boundary error tolerance in seconds (default 0.35)")
    ap.add_argument("--formal-readback", type=pathlib.Path, default=None, help="Optional formal-readback.json for baseline audit")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Optional path to write full JSON evaluation report")
    ap.add_argument("--summary-only", action="store_true", help="Omit per-edge 'rows' in stdout print")
    args = ap.parse_args()

    pred_obj = json.loads(args.predictions.read_text())
    gold_obj = json.loads(args.gold.read_text())
    fr_obj = json.loads(args.formal_readback.read_text()) if args.formal_readback else None

    report = evaluate_predictions(pred_obj, gold_obj, tolerance=args.tolerance, formal_readback_obj=fr_obj)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    to_print = dict(report)
    if args.summary_only:
        to_print.pop("rows", None)
    print(json.dumps(to_print, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
