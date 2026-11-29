"""M4B Cross-Chapter Drift Handler, Boundary Splitter & Coalescing Verifier.

Solves drifted M4B chapter markers (e.g. 《深夜书屋》) where an inter-chapter transition
`[outro_k + intro_{k+1}]` straddles `ch_k.end == ch_{k+1}.start`:
- Never vetoes `欢迎收听` in `ch_k`'s tail when part of a drifted inter-chapter transition.
- Matches across stitched cross-boundary windows `[boundary - pre, boundary + post]`.
- Splits cleanly at `ch_k.end / ch_{k+1}.start` into:
  - `outro_k = [outro_onset, ch_k.end]` (if `outro_onset < ch_k.end - 0.25s`)
  - `intro_{k+1} = [ch_{k+1}.start, intro_end]` (if `intro_end > ch_{k+1}.start + 0.30s`, else `none`)
- Verifies playback coalescing (`next.start <= prev.end + 0.08s`) chains consecutive segments
  into a single seamless seek!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .anchor_dsl import AnchorHit, CompiledRule, find_rule_occurrences
from .bgm_envelope import (
    SPEECH_SAFETY_MARGIN,
    IntroResolution,
    OutroResolution,
    is_cut_mid_sentence,
    resolve_intro_from_anchor,
    snap_cut_before_onset,
)
from .text_norm import WordSpan, detect_chapter_markers, plain_chars

COALESCE_TOLERANCE_SECONDS = 0.08


def stitch_cross_boundary_words(
    word_lists: Sequence[Sequence[WordSpan]],
    chapter_start: float,
) -> List[WordSpan]:
    """Merge & deduplicate overlapping word spans around an M4B chapter boundary."""
    merged: List[WordSpan] = []
    for wl in word_lists:
        for w in wl or ():
            merged.append(w)
    if not merged:
        return []
    merged.sort(key=lambda w: (w.start, w.end))

    dedup: List[WordSpan] = []
    for w in merged:
        if dedup:
            prev = dedup[-1]
            # Skip duplicate word from overlapping ASR windows
            if abs(w.start - prev.start) <= 0.12 and plain_chars(w.text) == plain_chars(prev.text):
                continue
            if w.start < prev.end - 0.04 and plain_chars(w.text) == plain_chars(prev.text):
                continue
        dedup.append(
            WordSpan(
                index=len(dedup),
                text=w.text,
                start=w.start,
                end=w.end,
                rel_start=w.start - chapter_start,
                rel_end=w.end - chapter_start,
            )
        )
    return dedup


def resolve_m4b_intro(
    chapter_start: float,
    chapter_end: float,
    stitched_words: Sequence[WordSpan],
    intro_rules: Sequence[CompiledRule],
    book_title: Optional[str] = None,
    vad_segments: Sequence[dict] = (),
    l1_hint_end: Optional[float] = None,
) -> Tuple[str, Optional[IntroResolution], str]:
    """Resolve an M4B chapter's intro across `[chapter_start - pre, chapter_start + post]`.

    Returns `(status, IntroResolution_or_None, reason)` where `status` is `'present'`, `'none'`, or `'unresolved'`.
    """
    if not stitched_words:
        return "unresolved", None, "no-words-in-m4b-intro-window"

    # Collect all intro rule hits (both full cross-boundary rules and partial-drift suffix rules)
    all_hits: List[Tuple[CompiledRule, AnchorHit]] = []
    for rule in intro_rules:
        if rule.kind != "intro":
            continue
        # Only use partial-drift suffix rules if `chapter_start > 1.0` (cannot drift at t=0.0!)
        if rule.is_partial_drift_suffix and chapter_start < 1.0:
            continue
        for h in find_rule_occurrences(rule, stitched_words, max_span_seconds=55.0):
            # Must occur near `chapter_start` (in `[chapter_start - 28s, chapter_start + 35s]`)
            if h.start < chapter_start - 28.0 or h.start > chapter_start + 35.0:
                continue
            # Partial drift suffix must start within `[chapter_start - 5s, chapter_start + 14s]`
            if rule.is_partial_drift_suffix and h.start > chapter_start + 14.0:
                continue
            all_hits.append((rule, h))

    # Also check ultra-short drifted tail fragment (`欢迎订阅` right at `[0.0 .. 4.5s]` before `第X集`)
    # in case no pre-window was available and `欢迎收听...后期制作` all landed before `chapter_start`!
    in_chapter_words = [w for w in stitched_words if w.start >= chapter_start - 0.05]
    if not all_hits and chapter_start > 1.0 and in_chapter_words:
        early_ws = [w for w in in_chapter_words if w.start <= chapter_start + 5.0]
        early_plain = plain_chars("".join(w.text for w in early_ws))
        if "欢迎订阅" in early_plain or "欢迎定阅" in early_plain:
            # Find last word of `订阅` in `stitched_words`
            stitched_idx_by_obj = {id(sw): si for si, sw in enumerate(stitched_words)}
            chars_acc = ""
            first_dy_idx = stitched_idx_by_obj[id(early_ws[0])]
            last_dy_idx = stitched_idx_by_obj[id(early_ws[-1])]
            for ew in early_ws:
                chars_acc += plain_chars(ew.text)
                if chars_acc.endswith("订阅") or chars_acc.endswith("定阅"):
                    last_dy_idx = stitched_idx_by_obj[id(ew)]
                    break
            synth_hit = AnchorHit(
                rule_id="m4b-drift-tail-dingyue",
                kind="intro",
                mode="syllables",
                first_word=first_dy_idx,
                last_word=last_dy_idx,
                start=early_ws[0].start,
                end=stitched_words[last_dy_idx].end,
                rel_start=early_ws[0].rel_start,
                rel_end=stitched_words[last_dy_idx].rel_end,
                score=0.95,
                edits=0,
                gap_tokens=0,
                matched_slots=4,
                text="".join(w.text for w in stitched_words[first_dy_idx : last_dy_idx + 1]),
            )
            res = resolve_intro_from_anchor(
                chapter_start=chapter_start,
                chapter_end=chapter_end,
                hit=synth_hit,
                words=stitched_words,
                book_title=book_title,
                vad_segments=vad_segments,
            )
            if res.ok and res.end > chapter_start + 0.30:
                return (
                    "present",
                    IntroResolution(
                        ok=True,
                        start=round(chapter_start, 3),
                        end=res.end,
                        core_start=round(chapter_start, 3),
                        core_end=res.core_end,
                        full_start=round(chapter_start, 3),
                        full_end=res.full_end,
                        used_full_range=res.used_full_range,
                        preserved_cold_open=False,
                        chapter_marker=res.chapter_marker,
                        reason="m4b-drifted-tail-dingyue-split",
                    ),
                    "m4b-drifted-tail-dingyue-split",
                )

    if not all_hits:
        return "unresolved", None, "no-m4b-intro-hit"

    # Prefer full non-partial rules, then longest/latest end within the opening credit block
    all_hits.sort(
        key=lambda item: (
            0 if not item[0].is_partial_drift_suffix else 1,
            -item[0].priority,
            -item[1].score,
            -item[1].end,
        )
    )

    best_rule, best_hit = all_hits[0]
    res = resolve_intro_from_anchor(
        chapter_start=chapter_start,
        chapter_end=chapter_end,
        hit=best_hit,
        words=stitched_words,
        book_title=book_title,
        vad_segments=vad_segments,
        l1_hint_end=l1_hint_end,
    )

    # Check if the ENTIRE intro + trailing BGM finished before `chapter_start`!
    # If `best_hit.end` (`欢迎订阅`) ended >2.2s BEFORE `chapter_start` (or `res.end < chapter_start + 2.0s`),
    # the ~3.8s trailing intro BGM already finished before `chapter_start`!
    if best_hit.end <= chapter_start + 0.15:
        if best_hit.end < chapter_start - 2.20 or not res.ok or res.end < chapter_start + 2.00:
            return "none", None, "m4b-intro-finished-before-chapter-start"
        if in_chapter_words and in_chapter_words[0].start <= chapter_start + 1.80:
            return "none", None, "m4b-intro-finished-before-chapter-start"

    if not res.ok:
        return "unresolved", None, res.reason

    if res.end <= chapter_start + 0.45:
        return "none", None, "m4b-intro-end-at-or-before-chapter-start"

    # Split cleanly at `chapter_start` if the transition straddled `chapter_start` OR matched a mid-intro drift suffix!
    force_chapter_start = (
        best_hit.start < chapter_start
        or best_rule.is_partial_drift_suffix
        or not res.preserved_cold_open
    )
    split_start = round(chapter_start, 3) if force_chapter_start else res.start
    split_res = IntroResolution(
        ok=True,
        start=split_start,
        end=res.end,
        core_start=split_start,
        core_end=max(split_start + 0.2, res.core_end),
        full_start=split_start,
        full_end=max(split_start + 0.2, res.full_end),
        used_full_range=res.used_full_range,
        preserved_cold_open=res.preserved_cold_open and not force_chapter_start,
        chapter_marker=res.chapter_marker,
        reason="m4b-cross-chapter-split+" + res.reason if (best_hit.start < chapter_start or best_rule.is_partial_drift_suffix) else res.reason,
    )
    return "present", split_res, split_res.reason


def resolve_m4b_outro(
    chapter_start: float,
    chapter_end: float,
    stitched_words: Sequence[WordSpan],
    outro_rules: Sequence[CompiledRule],
    intro_rules: Sequence[CompiledRule] = (),
    book_title: Optional[str] = None,
    vad_segments: Sequence[dict] = (),
    l1_hint_start: Optional[float] = None,
) -> Tuple[str, Optional[OutroResolution], str]:
    """Resolve an M4B chapter's outro across `[chapter_end - pre, chapter_end + post]`.

    Handles:
    1. Standard + forward-drifted transition (`本集播讲完毕...感谢收听 [欢迎收听...深夜书屋...]`)
       split cleanly at `[outro_onset, chapter_end]`.
    2. Late chapter marker where next chapter's `第X集` began slightly BEFORE `chapter_end`
       (clamped safely before `第X集` so 0 chapter announcements are ever eaten!).
    3. Drifted next-chapter intro starting before `chapter_end` on an intro-only M4B book.
    """
    if not stitched_words:
        return "unresolved", None, "no-words-in-m4b-outro-window"

    candidates: List[Tuple[int, float, AnchorHit]] = []
    for rule in outro_rules:
        if rule.kind != "outro":
            continue
        for h in find_rule_occurrences(rule, stitched_words, max_span_seconds=45.0):
            # Must begin within reasonable tail range `[chapter_end - 55s, chapter_end + 10s]`
            if h.start < chapter_end - 55.0 or h.start > chapter_end + 10.0:
                continue
            candidates.append((rule.priority, h.score, h))

    if candidates:
        # Sort by priority, score, and EARLIEST onset of the terminal closing block (`本集播讲完毕` before `欢迎收听`)
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2].start))
        for _, _, hit in candidates:
            # If the entire outro didn't start until AFTER `chapter_end`, then `ch_k` ended inside story!
            if hit.start >= chapter_end - 0.20:
                return "none", None, "m4b-outro-drifted-past-chapter-end"

            # Verify no story narrative of `ch_k` resumed between `hit` and `chapter_end`:
            # Check words in `(hit.last_word, chapter_end)`
            between_ws = [w for w in stitched_words[hit.last_word + 1 :] if w.start < chapter_end - 0.10]
            between_plain = plain_chars("".join(w.text for w in between_ws))

            # Check if another `播讲完毕` occurs later before `chapter_end` (meaning `hit` was a false early match)
            if "播讲完毕" in between_plain or "拨抢完毕" in between_plain:
                continue

            # Check if next chapter's spoken `第X集` drifted BEFORE `chapter_end`!
            in_tail_markers = [
                m
                for m in detect_chapter_markers(
                    stitched_words, book_title=book_title, min_word_index=hit.last_word + 1, max_rel_start=99999.0
                )
                if m.start < chapter_end - 0.15
            ]
            target_end = chapter_end
            if in_tail_markers:
                target_end = max(hit.end, in_tail_markers[0].start - SPEECH_SAFETY_MARGIN)
            elif len(between_plain) > 18:
                # Only allow long speech after `hit` if it is drifted `欢迎收听` or promo cues!
                allowed_tail = any(
                    kw in between_plain
                    for kw in ("欢迎收听", "喜马拉雅", "阅文", "联合出品", "深夜书屋", "小龙", "方片", "欢迎订阅", "新书", "主页", "感谢收听")
                )
                if not allowed_tail:
                    continue

            eff_hit_onset = hit.start
            for seg in vad_segments or ():
                vs, ve = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
                if hit.start - 0.45 <= vs < hit.start and ve >= hit.start - 0.02:
                    eff_hit_onset = min(eff_hit_onset, vs)

            prev_words = [w for w in stitched_words[: hit.first_word] if w.end <= hit.start + 0.05]
            if prev_words:
                last_story_end = prev_words[-1].end
                for seg in vad_segments or ():
                    vs, ve = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
                    if vs <= last_story_end + 0.05 and last_story_end < ve <= last_story_end + 0.40 and ve < eff_hit_onset - 0.05:
                        last_story_end = max(last_story_end, ve)
                gap = eff_hit_onset - last_story_end
                onset = eff_hit_onset - min(0.18, gap * 0.45) if gap >= 0.30 else 0.5 * (last_story_end + eff_hit_onset)
                if l1_hint_start is not None and last_story_end + 0.12 <= l1_hint_start <= onset:
                    onset = l1_hint_start
            else:
                onset = l1_hint_start if l1_hint_start is not None else eff_hit_onset - 0.15

            if onset < chapter_start + 10.0 or target_end <= onset + 0.25:
                continue

            return (
                "present",
                OutroResolution(
                    ok=True,
                    start=round(onset, 3),
                    end=round(target_end, 3),
                    anchor_start=round(hit.start, 3),
                    anchor_end=round(min(chapter_end, hit.end), 3),
                    reason="m4b-drifted-transition-split-at-chapter-end"
                    if "欢迎收听" in between_plain
                    else "m4b-outro-to-chapter-end",
                ),
                "m4b-outro-resolved",
            )

    return "unresolved", None, "no-m4b-outro-hit"


def verify_m4b_pair_coalescing(
    outro_range: dict,
    next_intro_range: dict,
    tolerance: float = COALESCE_TOLERANCE_SECONDS,
) -> dict:
    """Verify that consecutive M4B `outro_k` + `intro_{k+1}` coalesce into one seamless jump."""
    o_start = float(outro_range["start"])
    o_end = float(outro_range["end"])
    i_start = float(next_intro_range["start"])
    i_end = float(next_intro_range["end"])
    gap = i_start - o_end
    coalesces = (-1e-6 <= gap <= tolerance) and (o_end > o_start) and (i_end > i_start)
    return {
        "coalesces": coalesces,
        "boundaryGapSeconds": round(gap, 6),
        "toleranceSeconds": tolerance,
        "singleJumpFrom": o_start if coalesces else None,
        "singleJumpTarget": i_end if coalesces else None,
        "totalSkippedSeconds": round((o_end - o_start) + (i_end - i_start), 3) if coalesces else None,
    }
