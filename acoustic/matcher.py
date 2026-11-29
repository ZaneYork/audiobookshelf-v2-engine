"""L1 Acoustic Template Matching, Prefix Detection, M4B Boundary Splitting & Book Runner."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from .discovery import (
    AcousticTemplate,
    best_template_match_in_window,
    discover_book_templates,
    find_all_template_matches_in_window,
    jitter_frame_similarity,
)
from .envelope import expand_bgm_envelope, merge_speech_intervals, speech_duration_in_span
from .fingerprint import DEFAULT_CACHE_DIR, EdgeWindow, extract_edge_window


def select_discovery_chapters(
    units: list[dict[str, Any]],
    max_sample: int = 12,
    exclude_unit_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically sample 8-12 eligible chapters stratified across a book."""
    excl = exclude_unit_ids or set()
    eligible = [
        u for u in units
        if (float(u.get("end", u.get("chapterEnd", 0.0))) - float(u.get("start", u.get("chapterStart", 0.0)))) >= 25.0
        and u["unitId"] not in excl
    ]
    if len(eligible) <= max_sample:
        return eligible
    indices = np.linspace(0, len(eligible) - 1, max_sample, dtype=int)
    seen: set[int] = set()
    sampled: list[dict[str, Any]] = []
    for idx in indices:
        ii = int(idx)
        if ii not in seen:
            seen.add(ii)
            sampled.append(eligible[ii])
    return sampled


def _match_intro_prefix_against_primary(
    primary_tmpl: AcousticTemplate,
    window: EdgeWindow,
    min_prefix_sec: float = 5.5,
    min_mean_cos: float = 0.81,
) -> dict[str, Any] | None:
    """Detect when an episode shares a clean studio intro prefix before a variable promo/skit."""
    if primary_tmpl.duration < 9.0 or window.num_frames < 80:
        return None
    cs = window.chapter_start
    f0_cs = max(0, window.time_to_frame(cs))
    # Align opening 5.5s of primary template allowing negative lag (when episode starts 0..1.2s earlier)
    head_frames = min(60, primary_tmpl.num_frames, window.num_frames - f0_cs)
    if head_frames < 35:
        return None

    best_lag = 0  # lag = w_frame - (f0_cs + t_frame)
    best_head_sc = -1.0
    for lag in range(-12, 31):
        t0_idx = max(0, -lag)
        w0_idx = f0_cs + max(0, lag)
        rem = min(head_frames - t0_idx, window.num_frames - w0_idx)
        if rem < 30:
            continue
        t_sub_loud = primary_tmpl.valid[t0_idx : t0_idx + rem] & (primary_tmpl.rms_db[t0_idx : t0_idx + rem] > -58.0)
        if int(np.sum(t_sub_loud)) < 15:
            continue
        sim_h, ba_h, _ = jitter_frame_similarity(
            primary_tmpl.features[t0_idx : t0_idx + rem],
            primary_tmpl.valid[t0_idx : t0_idx + rem],
            window.features,
            window.valid,
            w0_idx,
            jitter=1,
        )
        scores = np.where(ba_h[t_sub_loud], sim_h[t_sub_loud], 0.0)
        sc = float(np.mean(scores))
        if sc > best_head_sc:
            best_head_sc = sc
            best_lag = lag

    if best_head_sc < 0.78:
        return None

    # Trace frame-by-frame similarity across full template length from best_lag
    t_start_idx = max(0, -best_lag)
    w_start_idx = f0_cs + max(0, best_lag)
    L = min(primary_tmpl.num_frames - t_start_idx, window.num_frames - w_start_idx)
    if L < 50:
        return None
    sim, both_act, _ = jitter_frame_similarity(
        primary_tmpl.features[t_start_idx : t_start_idx + L],
        primary_tmpl.valid[t_start_idx : t_start_idx + L],
        window.features,
        window.valid,
        w_start_idx,
        jitter=2,
    )
    t_loud = primary_tmpl.valid[t_start_idx : t_start_idx + L] & (primary_tmpl.rms_db[t_start_idx : t_start_idx + L] > -58.0)
    frame_scores = np.where(both_act, sim, 0.0)

    # Walk forward using 1.5s rolling active similarity (bridges brief 0.5s breath dips cleanly!)
    last_good = 0
    for i in range(L):
        if not t_loud[i]:
            continue
        win_s = max(0, i - 7)
        win_e = min(L, i + 8)
        sub_m = t_loud[win_s:win_e]
        roll_cos = float(np.mean(frame_scores[win_s:win_e][sub_m])) if np.any(sub_m) else 0.0
        if roll_cos >= 0.75 or frame_scores[i] >= 0.80:
            last_good = i + 1
        elif i >= 45 and float(np.mean(frame_scores[i : min(L, i + 15)])) < 0.65:
            break

    prefix_sec = last_good * window.step
    if prefix_sec < min_prefix_sec or (t_start_idx + last_good) * window.step >= primary_tmpl.duration - 1.0:
        return None

    loud_prefix = t_loud[:last_good]
    if int(np.sum(loud_prefix)) < 25:
        return None
    mean_prefix_cos = float(np.mean(frame_scores[:last_good][loud_prefix]))
    if mean_prefix_cos < min_mean_cos:
        return None

    raw_start = max(cs, window.frame_to_time(w_start_idx))
    raw_cp_end = window.frame_to_time(w_start_idx + last_good)

    # CRITICAL: Require a clean VAD pause (>= 0.22s) near `raw_cp_end` so we NEVER cut mid-sentence!
    speech_ivs = merge_speech_intervals(window.vad_segments)
    voiced_in_prefix = speech_duration_in_span(speech_ivs, raw_start, raw_cp_end)
    if voiced_in_prefix < 2.5:
        return None

    # Find speech segment ending near raw_cp_end and next speech segment starting after a pause
    pause_found = None
    for idx_s, (s0, e0) in enumerate(speech_ivs):
        if abs(e0 - raw_cp_end) <= 1.2:
            next_s = speech_ivs[idx_s + 1][0] if idx_s + 1 < len(speech_ivs) else (raw_cp_end + 1.0)
            if next_s - e0 >= 0.22:
                pause_found = (e0, next_s)
                break
    if pause_found is None:
        # Check if raw_cp_end itself already sits inside a clean non-speech gap >= 0.25s
        overlapping_seg = next((seg for seg in speech_ivs if seg[0] + 0.08 < raw_cp_end < seg[1] - 0.08), None)
        if overlapping_seg is not None:
            return None  # Would cut mid-speech -> veto!
        prev_e = max([e for s, e in speech_ivs if e <= raw_cp_end + 0.08], default=raw_start)
        next_s = min([s for s, e in speech_ivs if s >= raw_cp_end - 0.08], default=raw_cp_end + 0.8)
        if next_s - prev_e < 0.22:
            return None
        pause_found = (prev_e, next_s)

    prefix_speech_end, next_promo_onset = pause_found
    env = expand_bgm_envelope(
        kind="intro",
        anchor=(raw_start, prefix_speech_end),
        chapter_start=window.chapter_start,
        chapter_end=window.chapter_end,
        window=window,
        template_speech_bounds=(raw_start, prefix_speech_end),
    )
    # Clamp strictly before next_promo_onset - 0.18s using floor
    safe_end = min(env["end"], math.floor((next_promo_onset - 0.18) * 100.0) / 100.0)
    if safe_end <= env["start"] + 3.0:
        return None

    return {
        "hit": True,
        "kind": "intro",
        "matchType": "prefix",
        "l1Resolved": False,
        "mayHavePostIntroPromo": True,
        "templateId": primary_tmpl.template_id,
        "clusterIndex": primary_tmpl.cluster_index,
        "similarity": round(mean_prefix_cos, 4),
        "start": env["start"],
        "end": safe_end,
        "relativeStart": round(env["start"] - cs, 3),
        "relativeEnd": round(safe_end - cs, 3),
        "duration": round(safe_end - env["start"], 3),
        "templateRange": [round(raw_start, 3), round(raw_cp_end, 3)],
        "adjacentSpeechBoundary": round(next_promo_onset, 3),
        "residualBgmSeconds": 0.0,
        "m4bSplitBoundary": False,
        "extensionReasons": env["reasons"] + ["pause-bounded-studio-prefix"],
    }


def match_standard_edge(
    window: EdgeWindow,
    templates_by_kind: dict[str, list[AcousticTemplate]],
) -> dict[str, Any]:
    """Match a non-M4B intro or outro edge window against discovered multi-cluster templates."""
    kind = window.kind
    cs, ce = window.chapter_start, window.chapter_end
    tmpls = templates_by_kind.get(kind, [])

    # 1. Try primary templates first (full match)
    primary_tmpls = [t for t in tmpls if t.tier == "primary"]
    best_hit: tuple[AcousticTemplate, dict[str, Any]] | None = None
    for t in primary_tmpls:
        L = t.num_frames
        if kind == "intro":
            lo = max(0, window.time_to_frame(cs) - 5)
            hi = min(window.num_frames - L, window.time_to_frame(cs + 6.5))
        else:
            lo = max(0, window.time_to_frame(ce - 6.5) - L)
            hi = min(window.num_frames - L, window.time_to_frame(ce) - L + 5)
        h = best_template_match_in_window(t, window, min_offset=lo, max_offset=hi, min_mean_cos=0.83, max_bad_frac=0.16)
        if h is not None and (best_hit is None or h["meanCos"] > best_hit[1]["meanCos"]):
            best_hit = (t, h)

    if best_hit is not None:
        t, h = best_hit
        t_s, t_e = float(h["start"]), float(h["end"])
        sb0 = (t_s + t.speech_rel_bounds[0]) if t.speech_rel_bounds[0] is not None else None
        sb1 = (t_s + t.speech_rel_bounds[1]) if t.speech_rel_bounds[1] is not None else None
        env = expand_bgm_envelope(
            kind=kind,
            anchor=(t_s, t_e),
            chapter_start=cs,
            chapter_end=ce,
            window=window,
            template_speech_bounds=(sb0, sb1),
        )
        return {
            "hit": True,
            "kind": kind,
            "matchType": "full",
            "l1Resolved": True,
            "mayHavePostIntroPromo": False,
            "templateId": t.template_id,
            "clusterIndex": t.cluster_index,
            "supportCount": t.support_count,
            "similarity": round(float(h["meanCos"]), 4),
            "start": env["start"],
            "end": env["end"],
            "relativeStart": env["relativeStart"],
            "relativeEnd": env["relativeEnd"],
            "duration": env["duration"],
            "templateRange": [round(t_s, 3), round(t_e, 3)],
            "adjacentSpeechBoundary": env["adjacentSpeechBoundary"],
            "residualBgmSeconds": env["residualBgmSeconds"],
            "m4bSplitBoundary": False,
            "extensionReasons": env["reasons"],
        }

    # 2. For intros: try secondary (`tier == "prefix"`) clusters OR prefix of a primary template!
    if kind == "intro":
        prefix_tmpls = [t for t in tmpls if t.tier == "prefix"]
        best_sec: tuple[AcousticTemplate, dict[str, Any]] | None = None
        for t in prefix_tmpls:
            L = t.num_frames
            lo = max(0, window.time_to_frame(cs) - 5)
            hi = min(window.num_frames - L, window.time_to_frame(cs + 5.0))
            h = best_template_match_in_window(t, window, min_offset=lo, max_offset=hi, min_mean_cos=0.85, max_bad_frac=0.14)
            if h is not None and (best_sec is None or h["meanCos"] > best_sec[1]["meanCos"]):
                best_sec = (t, h)
        if best_sec is not None:
            t, h = best_sec
            t_s, t_e = float(h["start"]), float(h["end"])
            # Ensure we don't slice mid-speech right at t_e
            speech_ivs = merge_speech_intervals(window.vad_segments)
            mid_cut = next((seg for seg in speech_ivs if seg[0] + 0.10 < t_e < seg[1] - 0.10), None)
            if mid_cut is None:
                sb0 = (t_s + t.speech_rel_bounds[0]) if t.speech_rel_bounds[0] is not None else None
                sb1 = (t_s + t.speech_rel_bounds[1]) if t.speech_rel_bounds[1] is not None else None
                env = expand_bgm_envelope(
                    kind="intro",
                    anchor=(t_s, t_e),
                    chapter_start=cs,
                    chapter_end=ce,
                    window=window,
                    template_speech_bounds=(sb0, sb1),
                )
                return {
                    "hit": True,
                    "kind": "intro",
                    "matchType": "prefix",
                    "l1Resolved": False,
                    "mayHavePostIntroPromo": True,
                    "templateId": t.template_id,
                    "clusterIndex": t.cluster_index,
                    "supportCount": t.support_count,
                    "similarity": round(float(h["meanCos"]), 4),
                    "start": env["start"],
                    "end": env["end"],
                    "relativeStart": env["relativeStart"],
                    "relativeEnd": env["relativeEnd"],
                    "duration": env["duration"],
                    "templateRange": [round(t_s, 3), round(t_e, 3)],
                    "adjacentSpeechBoundary": env["adjacentSpeechBoundary"],
                    "residualBgmSeconds": 0.0,
                    "m4bSplitBoundary": False,
                    "extensionReasons": env["reasons"] + ["secondary-prefix-cluster"],
                }

        for pt in primary_tmpls:
            pref = _match_intro_prefix_against_primary(pt, window)
            if pref is not None:
                pref["supportCount"] = pt.support_count
                return pref

    return {
        "hit": False,
        "kind": kind,
        "matchType": "none",
        "l1Resolved": False,
        "start": None,
        "end": None,
        "relativeStart": None,
        "relativeEnd": None,
        "duration": 0.0,
    }


def match_m4b_edge(
    window: EdgeWindow,
    templates_by_kind: dict[str, list[AcousticTemplate]],
) -> dict[str, Any]:
    """Match & split M4B inter-chapter transitions straddling or drifted around `cs` / `ce`."""
    kind = window.kind
    cs, ce = window.chapter_start, window.chapter_end
    all_primary = [
        t for k in ("outro", "intro")
        for t in templates_by_kind.get(k, [])
        if t.tier == "primary"
    ]
    if not all_primary:
        return {
            "hit": False,
            "kind": kind,
            "matchType": "none",
            "l1Resolved": False,
            "start": None,
            "end": None,
            "relativeStart": None,
            "relativeEnd": None,
            "duration": 0.0,
        }

    # Find all atomic template occurrences across the cross-boundary window
    raw_hits: list[dict[str, Any]] = []
    tmpl_lookup = {t.template_id: t for t in all_primary}
    for t in all_primary:
        for h in find_all_template_matches_in_window(t, window, min_mean_cos=0.84, max_bad_frac=0.16):
            sb0 = (h["start"] + t.speech_rel_bounds[0]) if t.speech_rel_bounds[0] is not None else None
            sb1 = (h["start"] + t.speech_rel_bounds[1]) if t.speech_rel_bounds[1] is not None else None
            raw_hits.append({**h, "speechStart": sb0, "speechEnd": sb1, "duration": h["end"] - h["start"]})

    if not raw_hits:
        return {
            "hit": False,
            "kind": kind,
            "matchType": "none",
            "l1Resolved": False,
            "start": None,
            "end": None,
            "relativeStart": None,
            "relativeEnd": None,
            "duration": 0.0,
        }

    # Resolve overlapping hits (keep stronger duration * similarity)
    raw_hits.sort(key=lambda h: -(h["meanCos"] * (h["duration"] ** 0.35)))
    non_overlapping: list[dict[str, Any]] = []
    for h in raw_hits:
        if any(min(h["end"], c["end"]) - max(h["start"], c["start"]) > 1.5 for c in non_overlapping):
            continue
        non_overlapping.append(h)
    non_overlapping.sort(key=lambda h: h["start"])

    # Coalesce adjacent hits (e.g. [outro_template] + track-splice silence + [intro_template])
    speech_ivs = merge_speech_intervals(window.vad_segments)
    chains: list[dict[str, Any]] = []
    for h in non_overlapping:
        if not chains:
            chains.append({
                "start": h["start"],
                "end": h["end"],
                "speechStart": h["speechStart"],
                "speechEnd": h["speechEnd"],
                "components": [h],
            })
            continue
        prev = chains[-1]
        gap = h["start"] - prev["end"]
        gap_speech = speech_duration_in_span(speech_ivs, prev["end"] + 0.08, h["start"] - 0.08) if gap > 0.16 else 0.0
        if gap <= 4.5 and gap_speech < 0.32:
            prev["end"] = max(prev["end"], h["end"])
            if h["speechEnd"] is not None:
                prev["speechEnd"] = max(prev["speechEnd"] or h["speechEnd"], h["speechEnd"])
            if prev["speechStart"] is None:
                prev["speechStart"] = h["speechStart"]
            prev["components"].append(h)
        else:
            chains.append({
                "start": h["start"],
                "end": h["end"],
                "speechStart": h["speechStart"],
                "speechEnd": h["speechEnd"],
                "components": [h],
            })

    boundary = cs if kind == "intro" else ce
    # Select chain closest to/straddling the chapter boundary
    if kind == "intro":
        relevant = [ch for ch in chains if ch["start"] <= cs + 6.5 and ch["end"] >= cs - 39.5]
    else:
        relevant = [ch for ch in chains if ch["end"] >= ce - 6.5 and ch["start"] <= ce + 39.5]

    if not relevant:
        return {
            "hit": False,
            "kind": kind,
            "matchType": "none",
            "l1Resolved": False,
            "start": None,
            "end": None,
            "relativeStart": None,
            "relativeEnd": None,
            "duration": 0.0,
        }

    # Prefer chain overlapping [cs, ce], else closest to boundary
    relevant.sort(
        key=lambda ch: (
            0 if (min(ce, ch["end"]) - max(cs, ch["start"]) > 0.35) else 1,
            abs(0.5 * (ch["start"] + ch["end"]) - boundary),
        )
    )
    chosen = relevant[0]
    t_start = float(chosen["start"])
    t_end = float(chosen["end"])
    comps = chosen["components"]
    mean_sim = float(np.mean([c["meanCos"] for c in comps]))
    primary_comp = max(comps, key=lambda c: c["duration"])
    tmpl_obj = tmpl_lookup[primary_comp["templateId"]]

    if kind == "intro":
        if t_end <= cs + 0.30:
            # Entire studio transition drifted BEFORE chapter.start!
            return {
                "hit": False,
                "kind": "intro",
                "matchType": "drifted_outside",
                "l1Resolved": False,
                "m4bDriftedBeforeStart": True,
                "externalTransitionRange": [round(t_start, 3), round(t_end, 3)],
                "start": None,
                "end": None,
                "relativeStart": None,
                "relativeEnd": None,
                "duration": 0.0,
            }
        clipped_a = max(cs, t_start)
        clipped_b = min(ce, t_end)
        split_boundary = t_start < cs - 0.15
        sb1 = chosen["speechEnd"]
        if sb1 is not None and sb1 < cs:
            sb1 = cs
        env = expand_bgm_envelope(
            kind="intro",
            anchor=(clipped_a, clipped_b),
            chapter_start=cs,
            chapter_end=ce,
            window=window,
            template_speech_bounds=(max(cs, chosen["speechStart"] or cs), sb1),
        )
        reasons = list(env["reasons"])
        if split_boundary:
            reasons.append("m4b-cross-chapter-split-at-start")
        return {
            "hit": True,
            "kind": "intro",
            "matchType": "m4b_split" if split_boundary else "full",
            "l1Resolved": False,
            "requiresCrossBoundaryAsr": True,
            "mayHavePostIntroPromo": not split_boundary,
            "templateId": primary_comp["templateId"],
            "componentTemplateIds": [c["templateId"] for c in comps],
            "clusterIndex": tmpl_obj.cluster_index,
            "supportCount": tmpl_obj.support_count,
            "similarity": round(mean_sim, 4),
            "start": env["start"],
            "end": env["end"],
            "relativeStart": env["relativeStart"],
            "relativeEnd": env["relativeEnd"],
            "duration": env["duration"],
            "templateRange": [round(clipped_a, 3), round(clipped_b, 3)],
            "stitchedTransitionRange": [round(t_start, 3), round(t_end, 3)],
            "adjacentSpeechBoundary": env["adjacentSpeechBoundary"],
            "residualBgmSeconds": 0.0,
            "m4bSplitBoundary": split_boundary,
            "extensionReasons": reasons,
        }

    else:  # kind == "outro"
        if t_start >= ce - 0.30:
            # Transition started strictly AFTER chapter.end (belongs to next chapter's intro!)
            return {
                "hit": False,
                "kind": "outro",
                "matchType": "drifted_outside",
                "l1Resolved": False,
                "m4bDriftedAfterEnd": True,
                "externalTransitionRange": [round(t_start, 3), round(t_end, 3)],
                "start": None,
                "end": None,
                "relativeStart": None,
                "relativeEnd": None,
                "duration": 0.0,
            }
        clipped_a = max(cs, t_start)
        clipped_b = min(ce, t_end)
        split_boundary = t_end > ce + 0.15
        sb0 = chosen["speechStart"]
        if sb0 is not None and sb0 > ce:
            sb0 = ce
        env = expand_bgm_envelope(
            kind="outro",
            anchor=(clipped_a, clipped_b),
            chapter_start=cs,
            chapter_end=ce,
            window=window,
            template_speech_bounds=(sb0, min(ce, chosen["speechEnd"] or ce)),
            allow_post_speech=split_boundary,
        )
        reasons = list(env["reasons"])
        if split_boundary:
            reasons.append("m4b-cross-chapter-split-at-end")
        return {
            "hit": True,
            "kind": "outro",
            "matchType": "m4b_split" if split_boundary else "full",
            "l1Resolved": False,
            "requiresCrossBoundaryAsr": True,
            "templateId": primary_comp["templateId"],
            "componentTemplateIds": [c["templateId"] for c in comps],
            "clusterIndex": tmpl_obj.cluster_index,
            "supportCount": tmpl_obj.support_count,
            "similarity": round(mean_sim, 4),
            "start": env["start"],
            "end": env["end"],
            "relativeStart": env["relativeStart"],
            "relativeEnd": env["relativeEnd"],
            "duration": env["duration"],
            "templateRange": [round(clipped_a, 3), round(clipped_b, 3)],
            "stitchedTransitionRange": [round(t_start, 3), round(t_end, 3)],
            "adjacentSpeechBoundary": env["adjacentSpeechBoundary"],
            "residualBgmSeconds": env["residualBgmSeconds"],
            "m4bSplitBoundary": split_boundary,
            "extensionReasons": reasons,
        }


def is_book_m4b(book_entry: dict[str, Any]) -> bool:
    tracks = book_entry.get("tracks") or []
    units = book_entry.get("units") or []
    if any(str(t.get("path", t.get("filename", ""))).lower().endswith(".m4b") for t in tracks):
        return True
    if tracks and len(units) > len(tracks):
        return True
    return False


def _unit_bounds(u: dict[str, Any]) -> tuple[float, float]:
    cs = float(u["start"] if "start" in u else u["chapterStart"])
    ce = float(u["end"] if "end" in u else u["chapterEnd"])
    return cs, ce


def _no_hit_edge(kind: str) -> dict[str, Any]:
    return {
        "hit": False,
        "kind": kind,
        "matchType": "none",
        "l1Resolved": False,
        "start": None,
        "end": None,
        "relativeStart": None,
        "relativeEnd": None,
        "duration": 0.0,
    }


def run_book_l1(
    book_entry: dict[str, Any],
    target_units: list[dict[str, Any]] | None = None,
    discovery_units: list[dict[str, Any]] | None = None,
    exclude_discovery_unit_ids: set[str] | None = None,
    max_discovery_sample: int = 12,
    max_workers: int = 6,
    cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    on_progress: Callable[[int, int, str], None] | None = None,
    only_kind: str | None = None,
) -> dict[str, Any]:
    """Run full L1 discovery + edge matching + BGM envelope snapping for one book."""
    t0 = time.monotonic()
    m4b = is_book_m4b(book_entry)
    all_units = book_entry.get("units") or []
    if discovery_units is None:
        discovery_units = select_discovery_chapters(
            all_units, max_sample=max_discovery_sample, exclude_unit_ids=exclude_discovery_unit_ids
        )
    if target_units is None:
        selected = [u for u in all_units if u.get("selected60")]
        target_units = selected if selected else all_units

    active_kinds = (only_kind,) if only_kind in ("intro", "outro") and not m4b else ("intro", "outro")
    interior_sample = select_discovery_chapters(discovery_units, max_sample=min(6, len(discovery_units)))
    target_edge_keys = {(u["unitId"], k) for u in target_units for k in active_kinds}
    total_target_edges = len(target_units) * len(active_kinds)
    scanned_target_edges = 0
    last_emit_count = 0
    last_emit_t = t0

    def _maybe_emit(phase: str, force: bool = False) -> None:
        nonlocal last_emit_count, last_emit_t
        if on_progress is None:
            return
        now = time.monotonic()
        if force or (scanned_target_edges - last_emit_count >= 16) or (now - last_emit_t >= 2.0):
            last_emit_count = scanned_target_edges
            last_emit_t = now
            on_progress(scanned_target_edges, total_target_edges, phase)

    def _extract_one(item: tuple[tuple[str, str], dict[str, Any]]) -> tuple[tuple[str, str], EdgeWindow]:
        (uid, k), u = item
        cs, ce = _unit_bounds(u)
        win = extract_edge_window(
            unit_id=uid,
            chapter_id=u.get("chapterId", ""),
            title=u.get("title", ""),
            kind=k,
            chapter_start=cs,
            chapter_end=ce,
            parts=u["parts"],
            is_m4b=m4b,
            edge_seconds=45.0,
            m4b_cross_seconds=40.0,
            cache_dir=cache_dir,
        )
        return (uid, k), win

    def _extract_batch(batch_tasks: dict[tuple[str, str], dict[str, Any]], phase: str) -> None:
        nonlocal scanned_target_edges
        if not batch_tasks:
            return
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_extract_one, item) for item in batch_tasks.items()]
            try:
                for fut in as_completed(futs):
                    key, win = fut.result()
                    windows[key] = win
                    if key in target_edge_keys:
                        scanned_target_edges += 1
                    _maybe_emit(phase)
            except Exception:
                for fut in futs:
                    fut.cancel()
                raise
        _maybe_emit(phase, force=True)

    # Silero VAD is a small recurrent model: thread-local 1-thread inference across worker threads is ~4-5x faster
    # than serialized multi-threaded OpenMP; restore PyTorch thread count in `finally` so L2 FunASR keeps full threads.
    prev_torch_threads: int | None = None
    if max_workers > 1:
        try:
            import torch

            prev_torch_threads = int(torch.get_num_threads())
            if prev_torch_threads != 1:
                torch.set_num_threads(1)
        except Exception:
            prev_torch_threads = None

    try:
        # Stage 1: Extract only discovery + interior sample windows (<= 30 windows) and discover templates
        disc_tasks: dict[tuple[str, str], dict[str, Any]] = {}
        for u in discovery_units:
            for k in active_kinds:
                disc_tasks[(u["unitId"], k)] = u
        for u in interior_sample:
            disc_tasks[(u["unitId"], "interior")] = u

        windows: dict[tuple[str, str], EdgeWindow] = {}
        _extract_batch(disc_tasks, "l1_discover")

        disc_intro = [windows[(u["unitId"], "intro")] for u in discovery_units] if "intro" in active_kinds else []
        disc_outro = [windows[(u["unitId"], "outro")] for u in discovery_units] if "outro" in active_kinds else []
        disc_interior = [windows[(u["unitId"], "interior")] for u in interior_sample]

        templates = discover_book_templates(
            intro_windows=disc_intro,
            outro_windows=disc_outro,
            interior_windows=disc_interior,
            is_m4b=m4b,
        )

        # Stage 2: Extract remaining target windows ONLY for edge kinds that actually have templates
        if m4b:
            has_primary = any(t.tier == "primary" for k in ("intro", "outro") for t in templates.get(k, []))
            need_intro = has_primary
            need_outro = has_primary
        else:
            need_intro = ("intro" in active_kinds) and bool(templates.get("intro"))
            need_outro = ("outro" in active_kinds) and bool(templates.get("outro"))

        rem_tasks: dict[tuple[str, str], dict[str, Any]] = {}
        for u in target_units:
            uid = u["unitId"]
            if need_intro and (uid, "intro") not in windows:
                rem_tasks[(uid, "intro")] = u
            if need_outro and (uid, "outro") not in windows:
                rem_tasks[(uid, "outro")] = u

        _extract_batch(rem_tasks, "l1_match")
    finally:
        if prev_torch_threads is not None and prev_torch_threads != 1:
            try:
                import torch

                torch.set_num_threads(prev_torch_threads)
            except Exception:
                pass

    chapter_results: list[dict[str, Any]] = []
    intro_hits = 0
    outro_hits = 0
    intro_resolved = 0
    outro_resolved = 0

    for u in target_units:
        uid = u["unitId"]
        cs, ce = _unit_bounds(u)
        if need_intro:
            w_in = windows[(uid, "intro")]
            m_in = match_m4b_edge(w_in, templates) if m4b else match_standard_edge(w_in, templates)
        else:
            m_in = _no_hit_edge("intro")
        if need_outro:
            w_out = windows[(uid, "outro")]
            m_out = match_m4b_edge(w_out, templates) if m4b else match_standard_edge(w_out, templates)
        else:
            m_out = _no_hit_edge("outro")

        if m_in["hit"]:
            intro_hits += 1
            if m_in.get("l1Resolved"):
                intro_resolved += 1
        if m_out["hit"]:
            outro_hits += 1
            if m_out.get("l1Resolved"):
                outro_resolved += 1

        chapter_results.append({
            "unitId": uid,
            "chapterId": u.get("chapterId", ""),
            "chapterIndex": u.get("index", u.get("chapterIndex")),
            "title": u.get("title", ""),
            "chapterStart": cs,
            "chapterEnd": ce,
            "duration": round(ce - cs, 3),
            "intro": m_in,
            "outro": m_out,
        })

    # Verify M4B consecutive-chapter playback coalescing (`next.intro.start - prev.outro.end <= 0.08s`)
    coalesced_pairs: list[dict[str, Any]] = []
    if m4b and len(chapter_results) >= 2:
        sorted_chs = sorted(chapter_results, key=lambda c: c["chapterStart"])
        for idx in range(len(sorted_chs) - 1):
            c_prev = sorted_chs[idx]
            c_next = sorted_chs[idx + 1]
            if abs(c_next["chapterStart"] - c_prev["chapterEnd"]) <= 0.05:
                o_hit = c_prev["outro"]
                i_hit = c_next["intro"]
                if o_hit["hit"] and i_hit["hit"]:
                    gap = round(float(i_hit["start"]) - float(o_hit["end"]), 4)
                    coalesced_pairs.append({
                        "prevUnitId": c_prev["unitId"],
                        "nextUnitId": c_next["unitId"],
                        "prevTitle": c_prev["title"],
                        "nextTitle": c_next["title"],
                        "boundary": c_prev["chapterEnd"],
                        "outroRange": [o_hit["start"], o_hit["end"]],
                        "introRange": [i_hit["start"], i_hit["end"]],
                        "gapSeconds": gap,
                        "coalescesCleanly": abs(gap) <= 0.08,
                        "stitchedSkip": [o_hit["start"], i_hit["end"]],
                    })

    elapsed = time.monotonic() - t0
    return {
        "bookId": book_entry["bookId"],
        "title": book_entry["title"],
        "assetRevision": book_entry.get("assetRevision", ""),
        "isM4b": m4b,
        "discoverySampleCount": len(discovery_units),
        "discoveryUnitIds": [u["unitId"] for u in discovery_units],
        "templates": {
            "intro": [t.to_dict() for t in templates["intro"]],
            "outro": [t.to_dict() for t in templates["outro"]],
        },
        "summary": {
            "totalChapters": len(target_units),
            "introHits": intro_hits,
            "introL1Resolved": intro_resolved,
            "outroHits": outro_hits,
            "outroL1Resolved": outro_resolved,
            "totalHits": intro_hits + outro_hits,
            "totalL1Resolved": intro_resolved + outro_resolved,
            "wallSeconds": round(elapsed, 3),
        },
        "coalescedAdjacentPairs": coalesced_pairs,
        "chapters": chapter_results,
    }
