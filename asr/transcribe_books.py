#!/usr/bin/env python3
"""Batch runner & deterministic cache builder for v2 VAD-Segmented Local ASR.

Transcribes:
1. All 60 selected chapters (120 edges) across the 6 sample books from `env/book-sources.json`
2. All 20 untouched holdout M4B chapters (40 edges) from `env/holdout-chapters-20.json`

Writes deterministic per-edge caches under `asr/cache/edges/<unitId>_<kind>.json`
plus consolidated lookup manifests:
- `asr/cache/selected-120-index.json`
- `asr/cache/holdout-40-index.json`
- `asr/cache/benchmark-summary.json` (including auditable v1 vs v2 comparison)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import time
from typing import Any

from local_asr_v2 import ASR_DIR, DEFAULT_TOOLCHAIN_PATH, PIPELINE_VERSION, LocalAsrV2Engine

ENV_DIR = ASR_DIR.parent / "env"
DEFAULT_BOOK_SOURCES = ENV_DIR / "book-sources.json"
DEFAULT_HOLDOUT_SOURCES = ENV_DIR / "holdout-chapters-20.json"
DEFAULT_CACHE_DIR = ASR_DIR / "cache"
V1_BOUNDARIES_DIR = pathlib.Path("/Users/apple/Documents/abk/private-formal-abs/metadata/boundaries")


def atomic_write_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def edge_cache_identity(unit: dict[str, Any], kind: str) -> str:
    part = unit["parts"][0]
    ch_start = float(unit["start"]) if "start" in unit else float(unit["chapterStart"])
    ch_end = float(unit["end"]) if "end" in unit else float(unit["chapterEnd"])
    payload = {
        "pipelineVersion": PIPELINE_VERSION,
        "unitId": unit["unitId"],
        "chapterId": unit["chapterId"],
        "kind": kind,
        "chapterStart": round(ch_start, 6),
        "chapterEnd": round(ch_end, 6),
        "fileId": part["fileId"],
        "filename": part["filename"],
        "trackStartOffset": round(float(part["trackStartOffset"]), 6),
        "trackDuration": round(float(part["trackDuration"]), 6),
    }
    return "asr-v2-" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def collect_v1_baseline_stats(v1_dir: pathlib.Path = V1_BOUNDARIES_DIR) -> dict[str, Any]:
    """Read-only audit of v1 `tiered-asr-*.json` and `tiered-ctc-*.json` caches."""
    if not v1_dir.is_dir():
        return {"available": False}

    asr_total = 0
    asr_valid = 0
    asr_complete = 0
    asr_wall_sec = 0.0
    asr_audio_sec = 0.0
    by_provider: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {"runs": 0, "alignmentValid": 0, "alignmentComplete": 0, "wallSeconds": 0.0, "audioSeconds": 0.0, "reasons": collections.Counter()}
    )
    paraformer_neg_token0 = 0

    for p in sorted(v1_dir.glob("tiered-asr-*.json")):
        if "windows" in p.name or p.name == "llm-config.json":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        prov = d.get("provider")
        if not prov:
            continue
        asr_total += 1
        valid = bool(d.get("alignmentValid"))
        complete = bool(d.get("alignmentComplete"))
        wall = float((d.get("resource") or {}).get("inferenceAndAlignmentWallSeconds", 0.0))
        dur = float(d.get("duration") or 0.0)
        asr_valid += int(valid)
        asr_complete += int(complete)
        asr_wall_sec += wall
        asr_audio_sec += dur

        st = by_provider[prov]
        st["runs"] += 1
        st["alignmentValid"] += int(valid)
        st["alignmentComplete"] += int(complete)
        st["wallSeconds"] += wall
        st["audioSeconds"] += dur
        st["reasons"][str(d.get("alignmentReason"))] += 1

        if prov == "paraformer-zh-local":
            ts = (d.get("raw") or {}).get("timestamp") or []
            if ts and isinstance(ts[0], list) and len(ts[0]) == 2 and ts[0][0] < 0:
                paraformer_neg_token0 += 1

    ctc_total = 0
    ctc_valid = 0
    ctc_wall_sec = 0.0
    for p in sorted(v1_dir.glob("tiered-ctc-*.json")):
        if p.name == "llm-config.json":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        res = ((d.get("ctcAlignment") or {}).get("result")) or d
        ctc_total += 1
        ctc_valid += int(bool(res.get("alignmentValid")))
        ctc_wall_sec += float((res.get("resource") or {}).get("wallSeconds", 0.0))

    providers_clean = {
        k: {
            "runs": v["runs"],
            "alignmentValid": v["alignmentValid"],
            "alignmentValidRate": round(v["alignmentValid"] / max(1, v["runs"]), 4),
            "alignmentComplete": v["alignmentComplete"],
            "alignmentCompleteRate": round(v["alignmentComplete"] / max(1, v["runs"]), 4),
            "wallSeconds": round(v["wallSeconds"], 2),
            "audioSeconds": round(v["audioSeconds"], 2),
            "reasons": dict(v["reasons"]),
        }
        for k, v in by_provider.items()
    }

    return {
        "available": True,
        "asrRuns": asr_total,
        "asrAlignmentValid": asr_valid,
        "asrAlignmentValidRate": round(asr_valid / max(1, asr_total), 4),
        "asrAlignmentComplete": asr_complete,
        "asrAlignmentCompleteRate": round(asr_complete / max(1, asr_total), 4),
        "paraformerNegativeToken0Runs": paraformer_neg_token0,
        "ctcForcedAlignRuns": ctc_total,
        "ctcForcedAlignValid": ctc_valid,
        "ctcForcedAlignFailureRate": round((ctc_total - ctc_valid) / max(1, ctc_total), 4),
        "totalWallSeconds": round(asr_wall_sec + ctc_wall_sec, 2),
        "asrWallSeconds": round(asr_wall_sec, 2),
        "ctcWallSeconds": round(ctc_wall_sec, 2),
        "totalAudioDecodedSeconds": round(asr_audio_sec, 2),
        "byProvider": providers_clean,
    }


def run_split(
    engine: LocalAsrV2Engine,
    items: list[tuple[str, str, dict[str, Any]]],
    cache_dir: pathlib.Path,
    split_name: str,
    force_recompute: bool = False,
    skip_keys: set[str] | None = None,
) -> dict[str, Any]:
    edges_dir = cache_dir / "edges"
    edges_dir.mkdir(parents=True, exist_ok=True)

    records_list: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    t0 = time.monotonic()
    fresh_wall_sec = 0.0
    cache_hits = 0
    fresh_runs = 0
    skipped = 0

    total_edges = len(items) * 2
    done_edges = 0

    for book_id, book_title, unit in items:
        for kind in ("intro", "outro"):
            done_edges += 1
            edge_key = f"{unit['unitId']}:{kind}"
            if skip_keys and edge_key in skip_keys:
                skipped += 1
                continue

            cache_id = edge_cache_identity(unit, kind)
            cache_file = edges_dir / f"{unit['unitId']}_{kind}.json"

            record: dict[str, Any] | None = None
            if not force_recompute and cache_file.is_file():
                try:
                    loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                    if loaded.get("cacheId") == cache_id and loaded.get("alignmentValid") is True:
                        record = loaded
                        cache_hits += 1
                except Exception:
                    record = None

            if record is None:
                t_one = time.monotonic()
                record = engine.transcribe_edge(
                    unit=unit,
                    kind=kind,
                    book_id=book_id,
                    book_title=book_title,
                )
                elapsed = time.monotonic() - t_one
                fresh_wall_sec += elapsed
                fresh_runs += 1
                record["cacheId"] = cache_id
                record["edgeKey"] = edge_key
                atomic_write_json(cache_file, record)

            # Build compact summary entry in index (pointing to full file & carrying words + vadSegments directly!)
            records_list.append(record)
            by_key[edge_key] = record

            if done_edges % 10 == 0 or done_edges == total_edges:
                print(
                    f"[{split_name}] {done_edges}/{total_edges} edges | "
                    f"fresh={fresh_runs} cached={cache_hits} valid={sum(1 for r in records_list if r['alignmentValid'])}/{len(records_list)} "
                    f"wall={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

    valid_count = sum(1 for r in records_list if r["alignmentValid"])
    complete_count = sum(1 for r in records_list if r["alignmentComplete"])
    total_chunks = sum(len(r["asrChunks"]) for r in records_list)
    esc_chunks = sum(r["escalatedChunks"] for r in records_list)
    clamped_lead = sum(sum(c["clampedLeadingUnits"] for c in r["asrChunks"]) for r in records_list)
    clamped_term = sum(sum(c["clampedTerminalUnits"] for c in r["asrChunks"]) for r in records_list)
    total_audio_sec = sum(r["duration"] for r in records_list)
    total_speech_sec = sum(r["totalSpeechSeconds"] for r in records_list)
    sum_edge_wall = sum(r["edgeResource"]["edgeWallSeconds"] for r in records_list)

    stage_dist = collections.Counter(r["stageUsed"] for r in records_list)
    expanded_edges = [
        {
            "edgeKey": r["edgeKey"],
            "bookTitle": r["bookTitle"],
            "title": r["title"],
            "kind": r["kind"],
            "horizons": [h["horizonSeconds"] for h in r["windowHistory"]],
            "reasons": [h["expandReason"] for h in r["windowHistory"] if h["expandReason"]],
        }
        for r in records_list
        if len(r["windowHistory"]) > 1
    ]

    return {
        "pipelineVersion": PIPELINE_VERSION,
        "split": split_name,
        "totalEdges": len(records_list),
        "skippedL1Edges": skipped,
        "cacheHits": cache_hits,
        "freshInferences": fresh_runs,
        "alignmentValidCount": valid_count,
        "alignmentValidRate": round(valid_count / max(1, len(records_list)), 4),
        "alignmentCompleteCount": complete_count,
        "alignmentCompleteRate": round(complete_count / max(1, len(records_list)), 4),
        "totalAsrChunks": total_chunks,
        "escalatedToParaformerChunks": esc_chunks,
        "chunkEscalationRate": round(esc_chunks / max(1, total_chunks), 4),
        "clampedLeadingCifUnits": clamped_lead,
        "clampedTerminalCifUnits": clamped_term,
        "totalWindowAudioSeconds": round(total_audio_sec, 2),
        "totalVadSpeechSeconds": round(total_speech_sec, 2),
        "cumulativeEdgeWallSeconds": round(sum_edge_wall, 2),
        "freshRunWallSeconds": round(fresh_wall_sec, 2),
        "effectiveRTF": round(sum_edge_wall / max(1.0, total_audio_sec), 4),
        "stageDistribution": dict(stage_dist),
        "expandedWindows": expanded_edges,
        "edgesByKey": by_key,
        "edges": records_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain", type=pathlib.Path, default=DEFAULT_TOOLCHAIN_PATH)
    parser.add_argument("--book-sources", type=pathlib.Path, default=DEFAULT_BOOK_SOURCES)
    parser.add_argument("--holdout-sources", type=pathlib.Path, default=DEFAULT_HOLDOUT_SOURCES)
    parser.add_argument("--cache-dir", type=pathlib.Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="Ignore existing cache and recompute all edges")
    parser.add_argument("--skip-l1-json", type=pathlib.Path, default=None, help="Optional L1 file of pre-solved edges to skip")
    args = parser.parse_args()

    skip_keys: set[str] = set()
    if args.skip_l1_json and args.skip_l1_json.is_file():
        l1_data = json.loads(args.skip_l1_json.read_text(encoding="utf-8"))
        for k in l1_data.get("solvedEdgeKeys", []):
            skip_keys.add(k)

    book_sources = json.loads(args.book_sources.read_text(encoding="utf-8"))
    selected_items: list[tuple[str, str, dict[str, Any]]] = []
    for book_id, book in book_sources.items():
        for u in book["units"]:
            if u.get("selected60"):
                selected_items.append((book_id, book["title"], u))

    holdout_data = json.loads(args.holdout_sources.read_text(encoding="utf-8"))
    holdout_items: list[tuple[str, str, dict[str, Any]]] = []
    for ch in holdout_data["chapters"]:
        holdout_items.append((ch["bookId"], ch["bookTitle"], ch))

    print(
        f"Initializing LocalAsrV2Engine (threads={args.threads}) for "
        f"{len(selected_items)} selected chapters (120 edges) + {len(holdout_items)} holdout chapters (40 edges)...",
        flush=True,
    )
    t_init = time.monotonic()
    engine = LocalAsrV2Engine(toolchain_path=args.toolchain, threads=args.threads, preload_paraformer=True)
    init_sec = time.monotonic() - t_init
    print(f"Models loaded & SHA256 verified in {init_sec:.2f}s.", flush=True)

    sel_bundle = run_split(
        engine=engine,
        items=selected_items,
        cache_dir=args.cache_dir,
        split_name="selected-120",
        force_recompute=args.force,
        skip_keys=skip_keys,
    )
    atomic_write_json(args.cache_dir / "selected-120-index.json", sel_bundle)

    hold_bundle = run_split(
        engine=engine,
        items=holdout_items,
        cache_dir=args.cache_dir,
        split_name="holdout-40",
        force_recompute=args.force,
        skip_keys=skip_keys,
    )
    atomic_write_json(args.cache_dir / "holdout-40-index.json", hold_bundle)

    v1_stats = collect_v1_baseline_stats()

    # Collect representative fixed sample transcripts across the 4 spotlight books
    spotlight_samples: list[dict[str, Any]] = []
    spotlight_targets = [
        ("诡秘之主", "0104", "intro"),
        ("诡秘之主", "1864", "intro"),
        ("诡秘之主", "1963", "intro"),
        ("宿命之环", "002", "intro"),
        ("宿命之环", "003", "intro"),
        ("深夜书屋", "番外一百日", "intro"),
        ("深夜书屋", "第0049集", "intro"),
        ("深夜书屋", "第0049集", "outro"),
        ("深夜书屋", "第1564集", "outro"),
        ("异常生物见闻录", "0001", "outro"),
        ("异常生物见闻录", "0865", "outro"),
        ("大魏读书人", "第260集", "intro"),
        ("大魏读书人", "第1039集", "outro"),
    ]
    for r in sel_bundle["edges"]:
        for b_sub, c_sub, t_kind in spotlight_targets:
            if b_sub in r["bookTitle"] and c_sub in r["title"] and r["kind"] == t_kind:
                spotlight_samples.append(
                    {
                        "bookTitle": r["bookTitle"],
                        "chapterTitle": r["title"],
                        "kind": r["kind"],
                        "unitId": r["unitId"],
                        "windowBookRange": [r["start"], r["end"]],
                        "duration": r["duration"],
                        "isCrossChapterWindow": r["isCrossChapterWindow"],
                        "stageUsed": r["stageUsed"],
                        "alignmentValid": r["alignmentValid"],
                        "alignmentComplete": r["alignmentComplete"],
                        "wordCount": len(r["words"]),
                        "vadSegmentCount": len(r["vadSegments"]),
                        "firstWord": r["words"][0] if r["words"] else None,
                        "lastWord": r["words"][-1] if r["words"] else None,
                        "textPreview": r["text"][:220],
                    }
                )
                break

    all_total_edges = sel_bundle["totalEdges"] + hold_bundle["totalEdges"]
    all_valid_edges = sel_bundle["alignmentValidCount"] + hold_bundle["alignmentValidCount"]
    all_complete_edges = sel_bundle["alignmentCompleteCount"] + hold_bundle["alignmentCompleteCount"]
    all_wall_sec = round(sel_bundle["cumulativeEdgeWallSeconds"] + hold_bundle["cumulativeEdgeWallSeconds"], 2)

    summary = {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pipelineVersion": PIPELINE_VERSION,
        "modelColdLoadSeconds": engine.cold_load_seconds,
        "networkConnectionAttemptsRefused": max(
            (r.get("networkConnectionAttemptsRefused", 0) for r in sel_bundle["edges"] + hold_bundle["edges"]),
            default=0,
        ),
        "v1Baseline": v1_stats,
        "v2Selected120": {k: v for k, v in sel_bundle.items() if k not in ("edgesByKey", "edges")},
        "v2Holdout40": {k: v for k, v in hold_bundle.items() if k not in ("edgesByKey", "edges")},
        "v2Combined160": {
            "totalEdges": all_total_edges,
            "alignmentValidCount": all_valid_edges,
            "alignmentValidRate": round(all_valid_edges / max(1, all_total_edges), 4),
            "alignmentCompleteCount": all_complete_edges,
            "alignmentCompleteRate": round(all_complete_edges / max(1, all_total_edges), 4),
            "cumulativeEdgeWallSeconds": all_wall_sec,
            "speedupVsV1Selected120Wall": round(
                v1_stats.get("totalWallSeconds", 0.0) / max(0.1, sel_bundle["cumulativeEdgeWallSeconds"]), 2
            )
            if v1_stats.get("available")
            else None,
        },
        "spotlightSamples": spotlight_samples,
    }
    atomic_write_json(args.cache_dir / "benchmark-summary.json", summary)
    print(
        f"DONE! v2 combined {all_valid_edges}/{all_total_edges} alignmentValid "
        f"({summary['v2Combined160']['alignmentValidRate']*100:.2f}%), "
        f"selected-120 wall={sel_bundle['cumulativeEdgeWallSeconds']:.1f}s (vs v1 {v1_stats.get('totalWallSeconds', 0):.1f}s), "
        f"holdout-40 wall={hold_bundle['cumulativeEdgeWallSeconds']:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
