#!/usr/bin/env python3
"""CLI & batch runner for the L1 Multi-Cluster Acoustic Template & BGM Envelope Engine."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

# Allow running directly as `python acoustic/cli.py ...` or `python -m acoustic.cli ...`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from acoustic.envelope import expand_bgm_envelope
from acoustic.fingerprint import DEFAULT_CACHE_DIR
from acoustic.matcher import run_book_l1

DEFAULT_BOOK_SOURCES = Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/book-sources.json")
DEFAULT_HOLDOUT_20 = Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/holdout-chapters-20.json")
DEFAULT_OUTPUT_JSON = Path(__file__).resolve().parent / "l1-6books.json"


def run_all_6books_and_holdout(
    book_sources_path: Path = DEFAULT_BOOK_SOURCES,
    holdout_path: Path = DEFAULT_HOLDOUT_20,
    output_path: Path | None = DEFAULT_OUTPUT_JSON,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    t0 = time.monotonic()
    book_sources = json.loads(book_sources_path.read_text())
    holdout_data = json.loads(holdout_path.read_text()) if holdout_path.exists() else {"chapters": []}
    holdout_chapters = holdout_data.get("chapters") or []

    holdout_by_book: dict[str, list[dict[str, Any]]] = {}
    holdout_unit_ids: set[str] = set()
    for hch in holdout_chapters:
        holdout_by_book.setdefault(hch["bookId"], []).append(hch)
        holdout_unit_ids.add(hch["unitId"])

    books_out: list[dict[str, Any]] = []
    edges_120: dict[str, dict[str, Any]] = {}
    edges_holdout_40: dict[str, dict[str, Any]] = {}

    # Preserve canonical 6-book order from book-sources
    for book_id, book_entry in book_sources.items():
        all_units = book_entry.get("units") or []
        selected_units = [u for u in all_units if u.get("selected60")]
        if not selected_units:
            continue

        # Discovery uses ONLY the selected60 / non-holdout discovery sample (strict zero holdout leakage!)
        # Combine selected_units + any holdout_units for this book as evaluation targets in one pass
        extra_holdout = holdout_by_book.get(book_id, [])
        combined_targets = list(selected_units) + list(extra_holdout)

        # Use the 10 selected chapters as discovery sample (<= 12 chapters, 100% disjoint from holdout!)
        res = run_book_l1(
            book_entry=book_entry,
            target_units=combined_targets,
            discovery_units=selected_units,
            exclude_discovery_unit_ids=holdout_unit_ids,
            cache_dir=cache_dir,
        )

        selected_ids = {u["unitId"] for u in selected_units}
        sel_ch_results = [c for c in res["chapters"] if c["unitId"] in selected_ids]
        hold_ch_results = [c for c in res["chapters"] if c["unitId"] in holdout_unit_ids]

        # Recompute clean per-split summary
        sel_intro_hits = sum(1 for c in sel_ch_results if c["intro"]["hit"])
        sel_outro_hits = sum(1 for c in sel_ch_results if c["outro"]["hit"])
        sel_intro_res = sum(1 for c in sel_ch_results if c["intro"].get("l1Resolved"))
        sel_outro_res = sum(1 for c in sel_ch_results if c["outro"].get("l1Resolved"))

        for c in sel_ch_results:
            for kind in ("intro", "outro"):
                edges_120[f"{c['unitId']}:{kind}"] = {
                    "bookId": book_id,
                    "bookTitle": book_entry["title"],
                    "unitId": c["unitId"],
                    "chapterId": c["chapterId"],
                    "chapterIndex": c["chapterIndex"],
                    "title": c["title"],
                    "chapterStart": c["chapterStart"],
                    "chapterEnd": c["chapterEnd"],
                    **c[kind],
                }

        for c in hold_ch_results:
            for kind in ("intro", "outro"):
                edges_holdout_40[f"{c['unitId']}:{kind}"] = {
                    "bookId": book_id,
                    "bookTitle": book_entry["title"],
                    "unitId": c["unitId"],
                    "chapterId": c["chapterId"],
                    "chapterIndex": c["chapterIndex"],
                    "title": c["title"],
                    "chapterStart": c["chapterStart"],
                    "chapterEnd": c["chapterEnd"],
                    **c[kind],
                }

        books_out.append({
            "bookId": book_id,
            "title": book_entry["title"],
            "assetRevision": book_entry.get("assetRevision", ""),
            "isM4b": res["isM4b"],
            "discoverySampleCount": res["discoverySampleCount"],
            "discoveryUnitIds": res["discoveryUnitIds"],
            "templates": res["templates"],
            "selectedSummary": {
                "chapters": len(sel_ch_results),
                "introHits": sel_intro_hits,
                "introL1Resolved": sel_intro_res,
                "outroHits": sel_outro_hits,
                "outroL1Resolved": sel_outro_res,
                "totalHits": sel_intro_hits + sel_outro_hits,
                "totalL1Resolved": sel_intro_res + sel_outro_res,
            },
            "holdoutSummary": {
                "chapters": len(hold_ch_results),
                "introHits": sum(1 for c in hold_ch_results if c["intro"]["hit"]),
                "outroHits": sum(1 for c in hold_ch_results if c["outro"]["hit"]),
            } if hold_ch_results else None,
            "coalescedAdjacentPairs": res["coalescedAdjacentPairs"],
            "wallSeconds": res["summary"]["wallSeconds"],
            "selectedChapters": sel_ch_results,
            "holdoutChapters": hold_ch_results,
        })

    total_wall = round(time.monotonic() - t0, 3)
    payload = {
        "version": "l1-acoustic-v2.1",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "totalWallSeconds": total_wall,
        "globalSummary": {
            "selectedEdgesTotal": len(edges_120),
            "selectedHitsTotal": sum(1 for e in edges_120.values() if e["hit"]),
            "selectedL1ResolvedTotal": sum(1 for e in edges_120.values() if e.get("l1Resolved")),
            "selectedPrefixAnchorsTotal": sum(1 for e in edges_120.values() if e.get("matchType") == "prefix"),
            "holdoutEdgesTotal": len(edges_holdout_40),
            "holdoutHitsTotal": sum(1 for e in edges_holdout_40.values() if e["hit"]),
            "holdoutL1ResolvedTotal": sum(1 for e in edges_holdout_40.values() if e.get("l1Resolved")),
        },
        "books": books_out,
        "edges120": edges_120,
        "holdout40": edges_holdout_40,
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="L1 Multi-Cluster Acoustic Template & BGM Envelope Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("run-6books", help="Run L1 discovery & matching on all 6 books + 20 holdout chapters")
    p_bench.add_argument("--book-sources", type=Path, default=DEFAULT_BOOK_SOURCES)
    p_bench.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT_20)
    p_bench.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON)

    p_book = sub.add_parser("run-book", help="Run L1 on a single bookId from book-sources.json")
    p_book.add_argument("--book-sources", type=Path, default=DEFAULT_BOOK_SOURCES)
    p_book.add_argument("--book-id", type=str, required=True)
    p_book.add_argument("--output", type=Path, default=None)

    p_env = sub.add_parser("expand-envelope", help="Expand an intro/outro anchor using JSON stdin/file")
    p_env.add_argument("--input", type=str, default="-", help="JSON request file or '-' for stdin")

    args = parser.parse_args(argv)

    if args.cmd == "run-6books":
        res = run_all_6books_and_holdout(
            book_sources_path=args.book_sources,
            holdout_path=args.holdout,
            output_path=args.output,
        )
        print(json.dumps(res["globalSummary"], ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "run-book":
        sources = json.loads(args.book_sources.read_text())
        if args.book_id not in sources:
            raise SystemExit(f"Unknown bookId: {args.book_id}")
        res = run_book_l1(sources[args.book_id])
        txt = json.dumps(res, ensure_ascii=False, indent=2)
        if args.output:
            args.output.write_text(txt)
        else:
            print(txt)
        return 0

    if args.cmd == "expand-envelope":
        raw = sys.stdin.read() if args.input == "-" else Path(args.input).read_text()
        req = json.loads(raw)
        out = expand_bgm_envelope(
            kind=req["kind"],
            anchor=req["anchor"],
            chapter_start=req["chapterStart"],
            chapter_end=req["chapterEnd"],
            window=req.get("window"),
            parts=req.get("parts"),
            vad_segments=req.get("vadSegments"),
            asr_words=req.get("asrWords"),
            coords=req.get("coords", "source"),
            speech_margin_sec=req.get("speechMarginSec", 0.15),
            allow_pre_speech=req.get("allowPreSpeech", False),
            allow_post_speech=req.get("allowPostSpeech", False),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
