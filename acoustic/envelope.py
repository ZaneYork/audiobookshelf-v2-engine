"""Acoustic + VAD BGM Envelope Snapping (`expand_bgm_envelope`).

Snaps intro/outro anchors (from L1 acoustic templates or L3 text rules) to full
non-body BGM envelopes while strictly protecting cold-open speech, chapter
announcements ("第X集"), mid-sentence boundaries, and post-outro story codas.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .fingerprint import EdgeWindow, STEP, extract_edge_window


def merge_speech_intervals(
    vad_segments: list[dict[str, Any]] | None = None,
    asr_words: list[dict[str, Any]] | None = None,
    merge_gap: float = 0.10,
    min_word_dur: float = 0.03,
) -> list[tuple[float, float]]:
    """Combine VAD intervals and optional L2 ASR word spans into sorted merged speech intervals."""
    raw: list[tuple[float, float]] = []
    for seg in vad_segments or []:
        s = float(seg["start"] if isinstance(seg, dict) else seg[0])
        e = float(seg["end"] if isinstance(seg, dict) else seg[1])
        if e > s + 0.05:
            raw.append((s, e))
    for w in asr_words or []:
        s = float(w.get("sourceStart", w.get("start", 0.0)))
        e = float(w.get("sourceEnd", w.get("end", 0.0)))
        txt = str(w.get("text", w.get("word", ""))).strip()
        if txt and e >= s + min_word_dur:
            raw.append((s, e))
    if not raw:
        return []
    raw.sort(key=lambda x: (x[0], x[1]))
    merged: list[tuple[float, float]] = [raw[0]]
    for s, e in raw[1:]:
        ps, pe = merged[-1]
        if s <= pe + merge_gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def speech_duration_in_span(intervals: list[tuple[float, float]], span_start: float, span_end: float) -> float:
    if span_end <= span_start:
        return 0.0
    total = 0.0
    for s, e in intervals:
        if e <= span_start:
            continue
        if s >= span_end:
            break
        total += max(0.0, min(e, span_end) - max(s, span_start))
    return total


def _extract_db_curve(
    window: EdgeWindow | dict[str, Any] | None,
) -> tuple[np.ndarray | None, float, float]:
    if window is None:
        return None, 0.0, STEP
    if isinstance(window, EdgeWindow):
        return window.rms_db, float(window.window_start), float(window.step)
    if isinstance(window, dict):
        if "rms_db" in window and window["rms_db"] is not None:
            return np.asarray(window["rms_db"], dtype=np.float32), float(window.get("window_start", window.get("windowStart", 0.0))), float(window.get("step", STEP))
        if "rmsDb" in window and window["rmsDb"] is not None:
            return np.asarray(window["rmsDb"], dtype=np.float32), float(window.get("windowStart", window.get("window_start", 0.0))), float(window.get("step", STEP))
    return None, 0.0, STEP


def _walk_forward_bgm(
    rms_db: np.ndarray | None,
    win_start: float,
    step: float,
    from_sec: float,
    limit_sec: float,
    bgm_floor_db: float = -58.0,
    max_dip_frames: int = 4,
) -> float:
    """Walk forward from `from_sec` while audio energy stays above `bgm_floor_db`."""
    if rms_db is None or len(rms_db) == 0 or limit_sec <= from_sec:
        return from_sec
    f0 = max(0, int(round((from_sec - win_start) / step)))
    f1 = min(len(rms_db), int(round((limit_sec - win_start) / step)))
    if f0 >= f1:
        return from_sec
    last_active = f0
    dip = 0
    for f in range(f0, f1):
        if float(rms_db[f]) > bgm_floor_db:
            last_active = f + 1
            dip = 0
        else:
            dip += 1
            if dip > max_dip_frames:
                break
    return min(limit_sec, max(from_sec, win_start + last_active * step))


def _walk_backward_bgm(
    rms_db: np.ndarray | None,
    win_start: float,
    step: float,
    from_sec: float,
    floor_sec: float,
    bgm_floor_db: float = -58.0,
    max_dip_frames: int = 3,
    max_leadin_sec: float = 4.5,
) -> float:
    """Walk backward from `from_sec` across leading BGM fade-in until silence valley."""
    if rms_db is None or len(rms_db) == 0 or from_sec <= floor_sec:
        return from_sec
    eff_floor = max(floor_sec, from_sec - max_leadin_sec)
    f_end = min(len(rms_db), int(round((from_sec - win_start) / step)))
    f_min = max(0, int(round((eff_floor - win_start) / step)))
    if f_end <= f_min:
        return from_sec
    first_active = f_end
    dip = 0
    for f in range(f_end - 1, f_min - 1, -1):
        if float(rms_db[f]) > bgm_floor_db:
            first_active = f
            dip = 0
        else:
            dip += 1
            if dip > max_dip_frames:
                break
    return max(eff_floor, min(from_sec, win_start + first_active * step))


def expand_bgm_envelope(
    kind: str,
    anchor: tuple[float, float] | list[float] | dict[str, float],
    chapter_start: float,
    chapter_end: float,
    window: EdgeWindow | dict[str, Any] | None = None,
    parts: list[dict[str, Any]] | None = None,
    vad_segments: list[dict[str, Any]] | None = None,
    asr_words: list[dict[str, Any]] | None = None,
    template_speech_bounds: tuple[float | None, float | None] | None = None,
    coords: str = "source",
    speech_margin_sec: float = 0.18,
    max_pause_bridge_sec: float = 4.6,
    bgm_floor_db: float = -58.0,
    min_remaining_body_sec: float = 5.0,
    allow_pre_speech: bool = False,
    allow_post_speech: bool = False,
) -> dict[str, Any]:
    """Expand an intro/outro `[a, b]` anchor to cover its complete BGM/silence envelope safely.

    Args:
        kind: `"intro"` or `"outro"`.
        anchor: `[a, b]` or `{"start": a, "end": b}`. In source seconds when `coords="source"`,
            or chapter-relative `[0..dur]` when `coords="chapter"`.
        chapter_start, chapter_end: Chapter bounds in source/book seconds.
        window: Precomputed `EdgeWindow` or serialized window dict.
        parts: Optional ABS track `parts`; if `window` is None and `parts` is supplied,
            extracts/loads the cached acoustic+VAD window automatically.
        vad_segments: Optional override/additional VAD segments (`[{start, end}]`).
        asr_words: Optional L2 ASR words (`[{start, end, text}]`) for double speech-onset protection.
        template_speech_bounds: Optional `(first_speech_sec, last_speech_sec)` inside an L1 template
            so non-speech BGM tails/leads of a template never overlap early/late story speech.
        coords: `"source"` (default) or `"chapter"` (if inputs are chapter-relative).
    """
    if kind not in ("intro", "outro"):
        raise ValueError(f"Unsupported edge kind: {kind!r}")

    cs = float(chapter_start)
    ce = float(chapter_end)
    ch_dur = ce - cs
    offset = cs if coords == "chapter" else 0.0

    if isinstance(anchor, dict):
        raw_a = float(anchor["start"]) + offset
        raw_b = float(anchor["end"]) + offset
    else:
        raw_a = float(anchor[0]) + offset
        raw_b = float(anchor[1]) + offset

    a = max(cs, min(ce, raw_a))
    b = max(a, min(ce, raw_b))

    if window is None and parts:
        edge_sec = max(50.0, (b - cs + 12.0) if kind == "intro" else (ce - a + 12.0))
        window = extract_edge_window(
            unit_id="envelope-on-demand",
            kind=kind,
            chapter_start=cs,
            chapter_end=ce,
            parts=parts,
            edge_seconds=min(ch_dur, edge_sec),
            is_m4b=False,
        )

    win_vad: list[dict[str, Any]] = []
    if isinstance(window, EdgeWindow):
        win_vad = window.vad_segments
    elif isinstance(window, dict):
        win_vad = window.get("vadSegments") or window.get("vad_segments") or []

    shifted_vad = [
        {
            "start": float(s["start"] if isinstance(s, dict) else s[0]) + offset,
            "end": float(s["end"] if isinstance(s, dict) else s[1]) + offset,
        }
        for s in (vad_segments or [])
    ]
    shifted_words = [
        {
            "start": float(w.get("sourceStart", w.get("start", 0.0))) + (0.0 if "sourceStart" in w else offset),
            "end": float(w.get("sourceEnd", w.get("end", 0.0))) + (0.0 if "sourceEnd" in w else offset),
            "text": w.get("text", w.get("word", "")),
        }
        for w in (asr_words or [])
    ]

    speech_intervals = merge_speech_intervals(win_vad + shifted_vad, shifted_words)
    # Restrict speech intervals to [cs, ce]
    speech_intervals = [
        (max(cs, s), min(ce, e))
        for s, e in speech_intervals
        if min(ce, e) > max(cs, s) + 0.04
    ]

    rms_db, win_start, step = _extract_db_curve(window)
    reasons: list[str] = []
    adjacent_speech_boundary: float | None = None

    if kind == "intro":
        eff_intro_margin = float(speech_margin_sec) if asr_words else max(float(speech_margin_sec), 0.18)
        # 1. Check if target speech starts early inside non-speech BGM tail of an L1 template
        eff_b = b
        if template_speech_bounds and template_speech_bounds[1] is not None:
            tmpl_speech_end = max(cs, float(template_speech_bounds[1]))
            if tmpl_speech_end < eff_b - 0.20:
                early = next(
                    (s for s, e in speech_intervals if s > tmpl_speech_end + 0.20 and s < eff_b + eff_intro_margin and (e - s) >= 0.16),
                    None,
                )
                if early is not None:
                    eff_b = max(tmpl_speech_end, math.floor((early - eff_intro_margin) * 100.0) / 100.0)
                    reasons.append("clamp-before-early-chapter-speech")

        # 2. Leading envelope [cs, a]
        pre_speech_sec = speech_duration_in_span(speech_intervals, cs, max(cs, a - 0.12))
        if a <= cs + 0.05:
            snapped_start = cs
        elif allow_pre_speech or pre_speech_sec < 0.38:
            snapped_start = cs
            reasons.append("snap-intro-start-to-chapter-start")
        else:
            pre_segs = [(s, e) for s, e in speech_intervals if s < a - 0.12]
            cold_end = min(a, pre_segs[-1][1]) if pre_segs else cs
            floor_s = min(a, cold_end + eff_intro_margin)
            snapped_start = _walk_backward_bgm(rms_db, win_start, step, a, floor_s, bgm_floor_db=bgm_floor_db)
            reasons.append("preserve-cold-open-speech")

        # 3. Trailing BGM + pause before speech onset ("第X集" / story)
        # Never skip over a speech interval whose end extends past eff_b + 0.15s!
        next_speech = next(
            (
                s for s, e in speech_intervals
                if (s >= eff_b - 0.05 or (s > a + 1.5 and e > eff_b + 0.18)) and (e - s) >= 0.14
            ),
            None,
        )
        max_end_cap = max(snapped_start + 0.5, ce - min_remaining_body_sec)
        if next_speech is not None:
            adjacent_speech_boundary = round(next_speech, 3)
            # Use 10ms math.floor so 100ms frame grid / float rounding never nudges end toward speech onset
            floored_limit = math.floor((next_speech - eff_intro_margin) * 100.0) / 100.0
            safe_speech_limit = min(max_end_cap, floored_limit)
            eff_b = min(eff_b, safe_speech_limit)
        else:
            safe_speech_limit = max_end_cap

        bgm_tail_end = _walk_forward_bgm(
            rms_db, win_start, step, eff_b, safe_speech_limit, bgm_floor_db=bgm_floor_db
        )
        if bgm_tail_end > eff_b + 0.05:
            reasons.append("extend-trailing-intro-bgm")

        # Bridge [bgm_tail_end, safe_speech_limit] ONLY if it is genuinely low-energy pause/silence
        can_bridge_pause = False
        if next_speech is not None and 0.0 <= (next_speech - bgm_tail_end) <= max_pause_bridge_sec:
            if rms_db is not None and len(rms_db) > 0 and next_speech > bgm_tail_end + 0.2:
                g0 = max(0, int(round((bgm_tail_end - win_start) / step)))
                g1 = min(len(rms_db), int(round((safe_speech_limit - win_start) / step)))
                gap_p85 = float(np.percentile(rms_db[g0:g1], 85)) if g1 > g0 else -80.0
                can_bridge_pause = gap_p85 < -42.0
            else:
                can_bridge_pause = True

        if can_bridge_pause and next_speech is not None:
            snapped_end = max(snapped_start + 0.3, safe_speech_limit)
            if snapped_end > bgm_tail_end + 0.05:
                reasons.append("bridge-pause-to-speech-onset")
        else:
            snapped_end = min(bgm_tail_end, safe_speech_limit) if next_speech is not None else bgm_tail_end

        snapped_end = max(snapped_start, min(max_end_cap, math.floor(snapped_end * 1000.0) / 1000.0))

    else:  # kind == "outro"
        # 1. Check if target's final story speech overlaps non-speech BGM/silence lead-in of L1 template
        eff_a = a
        if template_speech_bounds and template_speech_bounds[0] is not None:
            tmpl_speech_start = min(ce, float(template_speech_bounds[0]))
            if tmpl_speech_start > eff_a + 0.20:
                late_story = [
                    e for s, e in speech_intervals
                    if e > eff_a - speech_margin_sec and e < tmpl_speech_start - 0.18 and (e - s) >= 0.16
                ]
                if late_story:
                    eff_a = min(tmpl_speech_start, max(late_story) + speech_margin_sec)
                    reasons.append("clamp-after-final-story-speech")

        # 2. Leading outro BGM fade-in before eff_a
        prev_segs = [(s, e) for s, e in speech_intervals if e <= eff_a + 0.05 and s < eff_a - 0.12]
        prev_speech_end = prev_segs[-1][1] if prev_segs else None
        if prev_speech_end is not None:
            adjacent_speech_boundary = round(prev_speech_end, 3)
        min_start_cap = max(
            cs + min_remaining_body_sec,
            (prev_speech_end + speech_margin_sec) if prev_speech_end is not None else (cs + min_remaining_body_sec),
        )
        if eff_a < min_start_cap and prev_speech_end is not None and eff_a > cs + 0.5:
            snapped_start = min(b, min_start_cap)
            if "clamp-after-final-story-speech" not in reasons:
                reasons.append("clamp-after-final-story-speech")
        else:
            walked = _walk_backward_bgm(
                rms_db,
                win_start,
                step,
                eff_a,
                min_start_cap,
                bgm_floor_db=bgm_floor_db,
                max_leadin_sec=4.5,
            )
            if walked < eff_a - 0.05:
                reasons.append("extend-leading-outro-bgm")
            snapped_start = walked

        # 3. Trailing envelope [b, ce] -> snap to chapter.end when no resumed story narrative!
        post_speech_sec = speech_duration_in_span(speech_intervals, min(ce, b + 0.20), ce)
        if b >= ce - 0.05:
            snapped_end = ce
        elif allow_post_speech or post_speech_sec < 0.45:
            snapped_end = ce
            reasons.append("snap-outro-end-to-chapter-end")
        else:
            post_segs = [(s, e) for s, e in speech_intervals if s >= b + 0.20 and (e - s) >= 0.18]
            coda_start = post_segs[0][0] if post_segs else ce
            limit_e = max(b, coda_start - speech_margin_sec)
            snapped_end = _walk_forward_bgm(rms_db, win_start, step, b, limit_e, bgm_floor_db=bgm_floor_db)
            reasons.append("preserve-post-outro-coda")

        snapped_start = max(cs + min_remaining_body_sec if ch_dur > 2 * min_remaining_body_sec else cs, min(snapped_start, snapped_end))

    residual_bgm = 0.0
    if kind == "outro" and snapped_end < ce - 0.05 and rms_db is not None:
        bgm_after = _walk_forward_bgm(rms_db, win_start, step, snapped_end, ce, bgm_floor_db=bgm_floor_db)
        residual_bgm = round(max(0.0, bgm_after - snapped_end), 3)

    out_start = cs if abs(snapped_start - cs) < 1e-4 else (
        math.ceil(snapped_start * 1000.0) / 1000.0 if kind == "outro" else round(snapped_start, 3)
    )
    out_end = ce if abs(snapped_end - ce) < 1e-4 else (
        math.floor(snapped_end * 1000.0) / 1000.0 if kind == "intro" else round(snapped_end, 3)
    )

    return {
        "kind": kind,
        "start": out_start,
        "end": out_end,
        "relativeStart": 0.0 if out_start == cs else round(out_start - cs, 3),
        "relativeEnd": math.floor((out_end - cs) * 1000.0) / 1000.0 if kind == "intro" else round(out_end - cs, 3),
        "duration": round(out_end - out_start, 3),
        "anchor": [round(a, 3), round(b, 3)],
        "adjacentSpeechBoundary": adjacent_speech_boundary,
        "residualBgmSeconds": residual_bgm,
        "reasons": reasons,
    }
