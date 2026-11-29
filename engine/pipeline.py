"""Integrated 3-Tier Audiobook Intro/Outro Recognition Pipeline (v2).

Tier 1 (L1): Multi-cluster cross-chapter acoustic template matching + 1-shot cluster semantic check.
Tier 2 (L2): VAD-segmented local FunASR word-timestamped transcription + cross-boundary M4B windows.
Tier 3 (L3): Cluster-level induced & reference Anchor DSL + post-intro tagline/promo handler
             + VAD BGM envelope + M4B drift boundary splitter + explicit `none` detector.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import ENGINE_VERSION
from .anchor_dsl import AnchorHit, CompiledRule, find_rule_occurrences
from .bgm_envelope import (
    SPEECH_SAFETY_MARGIN,
    IntroResolution,
    OutroResolution,
    detect_standalone_tail_promo,
    is_cut_mid_sentence,
    resolve_intro_from_anchor,
    resolve_outro_from_anchor,
)
from .m4b_drift import (
    COALESCE_TOLERANCE_SECONDS,
    resolve_m4b_intro,
    resolve_m4b_outro,
    stitch_cross_boundary_words,
    verify_m4b_pair_coalescing,
)
from .none_detector import classify_explicit_none, is_bonus_music_chapter
from .rule_induction import (
    InducedRuleBundle,
    estimate_llm_tokens_per_book,
    induce_album_rules_local,
)
from .text_norm import (
    WordSpan,
    detect_chapter_markers,
    normalize_transcript_words,
    plain_chars,
    simplify,
)


def is_m4b_book(book_meta: dict) -> bool:
    tracks = book_meta.get("tracks") or []
    if any(str(t.get("filename") or t.get("path") or "").lower().endswith(".m4b") for t in tracks):
        return True
    units = book_meta.get("units") or []
    if units:
        parts = units[0].get("parts") or []
        if any(str(p.get("filename") or p.get("filePath") or "").lower().endswith(".m4b") for p in parts):
            return True
    return False


@dataclass
class EdgeInputEvidence:
    """Normalized L1 + L2 evidence for one `(bookId, unitId, kind)` edge."""
    book_id: str
    book_title: str
    asset_revision: str
    unit_id: str
    chapter_id: str
    chapter_title: str
    chapter_start: float
    chapter_end: float
    kind: str  # 'intro' | 'outro'
    is_m4b: bool = False
    parts: List[dict] = field(default_factory=list)
    # Tier 1 (L1) acoustic match if discovered
    l1_hit: Optional[dict] = None          # Expected keys: matched(bool), start, end, similarity, clusterId, isPrefixOnly
    # Tier 2 (L2) transcripts & VAD
    primary_transcript: Optional[dict] = None
    cross_boundary_transcript: Optional[dict] = None
    adjacent_transcripts: List[dict] = field(default_factory=list)
    vad_segments: List[dict] = field(default_factory=list)


def _extract_edge_words_and_vad(ev: EdgeInputEvidence) -> Tuple[List[WordSpan], List[dict]]:
    """Extract normalized monotonic `WordSpan` stream (stitched if M4B cross-boundary exists) and VAD."""
    word_streams: List[List[WordSpan]] = []
    vad_all: List[dict] = list(ev.vad_segments or [])

    for tr in [ev.cross_boundary_transcript, ev.primary_transcript, *(ev.adjacent_transcripts or [])]:
        if not tr or not isinstance(tr, dict):
            continue
        ws = normalize_transcript_words(tr, ev.chapter_start)
        if ws:
            word_streams.append(ws)
        is_v2_abs = (
            tr.get("timestampCoordinateSystem") == "book-absolute"
            or str(tr.get("pipelineVersion", "")).startswith("local-asr-v2")
        )
        for v in tr.get("vadSegments") or tr.get("vad_segments") or []:
            if isinstance(v, dict) and "start" in v and "end" in v:
                vs = float(v["start"])
                ve = float(v["end"])
                if not is_v2_abs and "windowStart" not in v:
                    t_start = float(tr.get("start", 0.0))
                    t_dur = float(tr.get("duration", max(0.0, float(tr.get("end", t_start)) - t_start)))
                    if t_start > 200.0 and t_dur > 0.0 and ve <= t_dur + 1.0 and vs < 300.0:
                        vs += t_start
                        ve += t_start
                    elif t_start > 0.0 and t_start <= 200.0 and v.get("coordinate") == "window":
                        vs += t_start
                        ve += t_start
                vad_all.append({**v, "start": vs, "end": ve})

    if not word_streams:
        return [], vad_all
    if len(word_streams) == 1:
        return word_streams[0], vad_all
    return stitch_cross_boundary_words(word_streams, ev.chapter_start), vad_all


def verify_l1_cluster_semantically(
    cluster_kind: str,
    representative_words: Sequence[WordSpan],
    l1_start: float,
    l1_end: float,
    album_rules: Sequence[CompiledRule],
    chapter_title: str = "",
    chapter_dur: float = 600.0,
) -> Tuple[bool, str]:
    """1-shot semantic verification on a representative sample of an L1 acoustic cluster.

    Ensures an L1 cluster actually corresponds to an intro/outro credit/jingle rather than
    a bonus music chapter or accidental silence/hum match.
    """
    if is_bonus_music_chapter(chapter_title, chapter_dur, representative_words):
        return False, "l1-cluster-is-bonus-music-track"

    if not representative_words:
        # Pure instrumental jingle cluster (>3s) is valid only if chapter isn't a music track
        return (l1_end - l1_start) >= 3.0, "l1-pure-instrumental-jingle"

    span_words = [w for w in representative_words if w.end >= l1_start - 0.5 and w.start <= l1_end + 1.5]
    span_text = simplify("".join(w.text for w in span_words))
    span_plain = plain_chars(span_text)

    # Check if any album rule matches inside `[l1_start - 1s, l1_end + 2s]`
    for r in album_rules:
        if r.kind != cluster_kind:
            continue
        for h in find_rule_occurrences(r, span_words):
            return True, f"l1-verified-by-rule:{r.name}"

    if cluster_kind == "intro":
        if any(kw in span_text or kw in span_plain for kw in ("欢迎收听", "出品", "有声", "播讲", "制作", "订阅", "读书人", "江山", "见闻录", "诡秘", "宿命", "书屋")):
            return True, "l1-verified-by-intro-semantics"
    else:
        if any(kw in span_text or kw in span_plain for kw in ("完毕", "感谢", "收听", "下集", "搜索", "故事先讲", "主页", "订阅", "房租", "结算")):
            return True, "l1-verified-by-outro-semantics"

    return False, "l1-cluster-lacks-edge-semantics"


def evaluate_single_edge(
    ev: EdgeInputEvidence,
    bundle: InducedRuleBundle,
    verified_l1_clusters: Optional[Dict[str, bool]] = None,
) -> dict:
    """Run Tier 1 -> Tier 2 -> Tier 3 recognition + safety invariants on a single chapter edge."""
    c_start = float(ev.chapter_start)
    c_end = float(ev.chapter_end)
    c_dur = c_end - c_start
    words, vad_segments = _extract_edge_words_and_vad(ev)

    # Safety 0: Bonus theme-music / OST track -> always `none`!
    if is_bonus_music_chapter(ev.chapter_title, c_dur, words):
        return _format_prediction_row(
            ev=ev,
            status="none",
            start=None,
            end=None,
            tier="L3-music-track-guard",
            reason="bonus-theme-music-track-preserved",
        )

    intro_rules = [r for r in bundle.rules if r.kind == "intro"]
    outro_rules = [r for r in bundle.rules if r.kind == "outro"]

    # Check Tier 1 (L1) acoustic match (supports both `hit`/`templateId` and `matched`/`clusterId`)
    l1_matched = bool(ev.l1_hit and (ev.l1_hit.get("hit") or ev.l1_hit.get("matched")))
    l1 = ev.l1_hit if l1_matched else None
    l1_sim = float((ev.l1_hit or {}).get("similarity") or 0.0)
    l1_cluster_id = str((l1 or {}).get("templateId") or (l1 or {}).get("clusterId") or "default")
    l1_sem_ok = True if verified_l1_clusters is None else verified_l1_clusters.get(l1_cluster_id, True)

    l1_start = float(l1["start"]) if (l1 and l1_sem_ok and l1.get("start") is not None) else None
    l1_end = float(l1["end"]) if (l1 and l1_sem_ok and l1.get("end") is not None) else None
    # For non-M4B outros, `templateRange[0]` is the exact cross-chapter changepoint where the
    # recorded outro begins (avoiding walking backward into chapter-specific story fade-out BGM!).
    l1_tmpl_range = (l1 or {}).get("templateRange")
    if ev.kind == "outro" and l1_start is not None and isinstance(l1_tmpl_range, list) and len(l1_tmpl_range) == 2:
        l1_start = max(l1_start, float(l1_tmpl_range[0]))
    l1_is_prefix = bool(
        ev.is_m4b  # M4B drifted containers always verify boundaries via cross-chapter L2/L3
        or (l1 or {}).get("isPrefixOnly", False)
        or (l1 or {}).get("matchType") == "prefix"
        or (l1 or {}).get("mayHavePostIntroPromo", False)
        or (l1 is not None and l1.get("l1Resolved") is False)
    )

    # =========================================================================
    # INTRO EDGE EVALUATION
    # =========================================================================
    if ev.kind == "intro":
        # Tier 1 (L1) Direct Resolution when `l1Resolved == True` (0 per-chapter ASR/LLM needed!)
        # Only defer to L2+L3 if L2 words reveal a post-intro promo/tagline right after `l1_end` (e.g. 番外一百日).
        if l1_start is not None and l1_end is not None and not l1_is_prefix:
            has_post_l1_promo = False
            safe_l1_end = l1_end
            # On 0-ASR L1 intros, add 80ms plosive-onset cushion before 100ms-quantized VAD boundary
            if not words and l1 and l1.get("adjacentSpeechBoundary") is not None:
                safe_l1_end = min(safe_l1_end, float(l1["adjacentSpeechBoundary"]) - 0.23)
            if words:
                in_chap_ws = [w for w in words if w.start >= c_start - 0.15]
                markers = detect_chapter_markers(in_chap_ws, book_title=ev.book_title, min_word_index=0)
                if markers:
                    first_cm = markers[0]
                    # Ensure L1 never crosses spoken chapter announcement
                    if first_cm.start >= c_start + 2.5 and safe_l1_end > first_cm.start - 0.10:
                        safe_l1_end = max(l1_start + 0.5, first_cm.start - SPEECH_SAFETY_MARGIN)
                    # Check if a post-intro promo/tagline sits between `safe_l1_end` and `first_cm.start`
                    post_l1_ws = [w for w in in_chap_ws if safe_l1_end + 0.10 <= w.start < first_cm.start - 0.10]
                    if len(post_l1_ws) >= 4 and (first_cm.start - safe_l1_end) >= 2.5:
                        has_post_l1_promo = True
            if not has_post_l1_promo and safe_l1_end > l1_start + 0.5 and (c_end - safe_l1_end) >= 10.0:
                safe_s = c_start if (l1_start - c_start) <= 4.0 else l1_start
                return _format_prediction_row(
                    ev=ev,
                    status="present",
                    start=safe_s,
                    end=safe_l1_end,
                    core_range=(safe_s, safe_l1_end),
                    full_range=(safe_s, safe_l1_end),
                    tier="L1-acoustic",
                    reason="l1-full-acoustic-template",
                    extra={"l1ClusterId": l1_cluster_id, "l1Similarity": round(l1_sim, 4)},
                )

        # M4B Cross-Chapter Drift Intro Handler (handles straddling, mid-intro start, and pre-start completion)
        if ev.is_m4b and words:
            m4b_status, m4b_res, m4b_reason = resolve_m4b_intro(
                chapter_start=c_start,
                chapter_end=c_end,
                stitched_words=words,
                intro_rules=intro_rules,
                book_title=ev.book_title,
                vad_segments=vad_segments,
                l1_hint_end=l1_end if (l1 is not None and l1.get("matchType") != "prefix") else None,
            )
            if m4b_status == "present" and m4b_res is not None:
                tier_m4b = (
                    "L1+L2+L3-m4b"
                    if (l1_end is not None and not m4b_res.used_full_range and abs(m4b_res.end - l1_end) <= 1.5)
                    else ("L2+L3-m4b-drift" if "split" in m4b_reason else "L2+L3-anchor")
                )
                return _enforce_intro_invariants_and_format(
                    ev=ev,
                    res=m4b_res,
                    words=words,
                    tier=tier_m4b,
                )
            if m4b_status == "none":
                return _format_prediction_row(
                    ev=ev,
                    status="none",
                    start=None,
                    end=None,
                    tier="L2+L3-m4b-drift-none",
                    reason=m4b_reason,
                )

        # Standard / Hybrid L1+L3 Intro Anchor Evaluation
        if words:
            in_chap_words = [w for w in words if w.start >= c_start - 0.15]
            opening_markers = detect_chapter_markers(in_chap_words, book_title=ev.book_title, min_word_index=0)
            first_opening_cm_idx = opening_markers[0].marker_word_index if opening_markers else 999999
            all_hits: List[Tuple[CompiledRule, AnchorHit]] = []
            for rule in intro_rules:
                if rule.is_partial_drift_suffix and not ev.is_m4b:
                    continue
                for h in find_rule_occurrences(rule, in_chap_words, max_span_seconds=48.0):
                    # Studio credit anchor must start in opening and NEVER span across `第X集`!
                    if h.rel_start <= 35.0 and h.last_word < first_opening_cm_idx:
                        all_hits.append((rule, h))

            if all_hits:
                # Prefer highest-priority rule, cleanest score, and tightest studio-credit span (`gap_tokens`)
                all_hits.sort(key=lambda it: (-it[0].priority, -it[1].score, it[1].gap_tokens, -it[1].matched_slots))
                best_rule, best_hit = all_hits[0]
                res = resolve_intro_from_anchor(
                    chapter_start=c_start,
                    chapter_end=c_end,
                    hit=best_hit,
                    words=in_chap_words,
                    book_title=ev.book_title,
                    vad_segments=vad_segments,
                    l1_hint_end=l1_end,
                )
                if res.ok:
                    tier_label = (
                        "L1+L2+L3-hybrid"
                        if l1_end is not None
                        else "L2+L3-anchor"
                    )
                    return _enforce_intro_invariants_and_format(
                        ev=ev,
                        res=res,
                        words=in_chap_words,
                        tier=tier_label,
                        rule_id=best_rule.id,
                    )

        # Fallback to verified L1 template even when ASR had severe BGM corruption (e.g. prefix or full L1)
        if l1_start is not None and l1_end is not None:
            safe_s = c_start if (l1_start - c_start) <= 4.5 else l1_start
            safe_e = l1_end
            # Clamp before any detected chapter marker in `words`
            if words:
                in_chap_words = [w for w in words if w.start >= c_start - 0.15]
                markers = detect_chapter_markers(in_chap_words, book_title=ev.book_title, min_word_index=0)
                for cm in markers:
                    if cm.start >= c_start + 3.0:
                        safe_e = min(safe_e, cm.start - SPEECH_SAFETY_MARGIN)
                        break
                        
            if safe_e > safe_s + 1.5 and (c_end - safe_e) >= 10.0:
                return _format_prediction_row(
                    ev=ev,
                    status="present",
                    start=safe_s,
                    end=safe_e,
                    core_range=(safe_s, safe_e),
                    full_range=(safe_s, safe_e),
                    tier="L1-acoustic",
                    reason="l1-acoustic-template-verified",
                    extra={"l1ClusterId": l1_cluster_id, "l1Similarity": round(l1_sim, 4)},
                )

        # Explicit `none` check
        is_none, none_reason = classify_explicit_none(
            kind="intro",
            chapter_title=ev.chapter_title,
            chapter_start=c_start,
            chapter_end=c_end,
            words=words,
            book_title=ev.book_title,
            l1_max_similarity=l1_sim,
            album_has_kind_rules=bool(intro_rules),
        )
        if is_none:
            return _format_prediction_row(
                ev=ev, status="none", start=None, end=None, tier="L3-none-detector", reason=none_reason
            )

        return _format_prediction_row(
            ev=ev, status="unresolved", start=None, end=None, tier="unresolved", reason=none_reason
        )

    # =========================================================================
    # OUTRO EDGE EVALUATION
    # =========================================================================
    # 1. Tier 1 (L1) Direct Resolution on non-M4B books (and M4B when no L2 cross-boundary words exist)
    if l1_start is not None and l1_end is not None and not l1_is_prefix and (not ev.is_m4b or not words):
        safe_s = max(c_start + 10.0, l1_start)
        safe_e = l1_end
        if words:
            overlapping_prev = [w for w in words if w.start < safe_s - 0.12 and w.end > safe_s + 0.08]
            if overlapping_prev:
                safe_s = min(safe_e - 0.5, overlapping_prev[-1].end + 0.08)
        if safe_e > safe_s + 1.0:
            return _format_prediction_row(
                ev=ev,
                status="present",
                start=safe_s,
                end=safe_e,
                core_range=(safe_s, safe_e),
                full_range=(safe_s, safe_e),
                tier="L1-acoustic",
                reason="l1-full-outro-template",
                extra={"l1ClusterId": l1_cluster_id, "l1Similarity": round(l1_sim, 4)},
            )

    # 2. M4B Cross-Chapter Drift Outro Handler (uses clean speech-boundary onset without walking into story SFX)
    if ev.is_m4b and words:
        m4b_st, m4b_ores, m4b_oreason = resolve_m4b_outro(
            chapter_start=c_start,
            chapter_end=c_end,
            stitched_words=words,
            outro_rules=outro_rules,
            intro_rules=intro_rules,
            book_title=ev.book_title,
            vad_segments=vad_segments,
            l1_hint_start=None,
        )
        if m4b_st == "present" and m4b_ores is not None:
            tier_m4b_out = (
                "L1+L2+L3-m4b"
                if l1_start is not None
                else ("L2+L3-m4b-drift" if "drifted" in m4b_ores.reason else "L2+L3-anchor")
            )
            return _format_prediction_row(
                ev=ev,
                status="present",
                start=m4b_ores.start,
                end=m4b_ores.end,
                core_range=(m4b_ores.start, m4b_ores.end),
                full_range=(m4b_ores.start, m4b_ores.end),
                tier=tier_m4b_out,
                reason=m4b_ores.reason,
            )
        if m4b_st == "none":
            return _format_prediction_row(
                ev=ev, status="none", start=None, end=None, tier="L2+L3-m4b-drift-none", reason=m4b_oreason
            )

    # 3. Standard L3 Anchor + Post-Story Promo Evaluation
    if words:
        in_chap_words = [w for w in words if w.start <= c_end + 0.30]
        outro_hits: List[Tuple[CompiledRule, AnchorHit]] = []
        for rule in outro_rules:
            for h in find_rule_occurrences(rule, in_chap_words, max_span_seconds=45.0):
                if h.start >= c_end - 165.0:
                    outro_hits.append((rule, h))

        # Sort by priority, score, and earliest valid terminal onset
        outro_hits.sort(key=lambda it: (-it[0].priority, -it[1].score, it[1].start))
        for rule, h in outro_hits:
            ores = resolve_outro_from_anchor(
                chapter_start=c_start,
                chapter_end=c_end,
                hit=h,
                words=in_chap_words,
                allow_m4b_drift=ev.is_m4b,
                l1_hint_start=l1_start,
                vad_segments=vad_segments,
            )
            if ores.ok:
                tier_label = (
                    "L1+L2+L3-hybrid"
                    if l1_start is not None
                    else "L2+L3-anchor"
                )
                return _format_prediction_row(
                    ev=ev,
                    status="present",
                    start=ores.start,
                    end=ores.end,
                    core_range=(ores.start, ores.end),
                    full_range=(ores.start, ores.end),
                    tier=tier_label,
                    reason=ores.reason,
                    extra={"ruleId": rule.id},
                )

        # Check standalone post-story new-book promo (e.g. 大魏 Ep 1039 / 深夜书屋 Ep 1564 最终章)
        promo_res = detect_standalone_tail_promo(c_start, c_end, in_chap_words, vad_segments=vad_segments)
        if promo_res is not None and promo_res.ok:
            return _format_prediction_row(
                ev=ev,
                status="present",
                start=promo_res.start,
                end=promo_res.end,
                core_range=(promo_res.start, promo_res.end),
                full_range=(promo_res.start, promo_res.end),
                tier="L2+L3-tail-promo",
                reason=promo_res.reason,
            )

    # 4. Fallback to verified L1 outro template (e.g. when loud BGM obscured ASR or M4B drift exceeded 30s ASR window)
    if l1_start is not None and l1_end is not None:
        safe_s = max(c_start + 10.0, l1_start)
        safe_e = min(c_end, l1_end)
        # If M4B outro started earlier than the 30s L2 ASR window, align `safe_s` to the first
        # cached Silero VAD speech onset inside `[l1_start + 1.0s, words[0].start]`!
        if ev.is_m4b and words and words[0].start > safe_s + 3.0 and ev.parts:
            try:
                from acoustic.fingerprint import extract_edge_window

                ac_win = extract_edge_window(
                    ev.unit_id, "outro", c_start, c_end, ev.parts, edge_seconds=max(55.0, c_end - safe_s + 10.0), is_m4b=True
                )
                for vseg in ac_win.vad_segments or []:
                    vs = float(vseg["start"])
                    if safe_s + 1.0 <= vs < words[0].start - 0.5:
                        safe_s = vs - SPEECH_SAFETY_MARGIN
                        break
            except Exception:
                pass
        if words:
            story_before = [w for w in words if w.start < safe_s - 0.05 and w.end > safe_s]
            if story_before:
                safe_s = min(safe_e - 1.0, story_before[-1].end + 0.08)
            if ev.is_m4b:
                tail_markers = [
                    m
                    for m in detect_chapter_markers(words, book_title=ev.book_title, min_word_index=0, max_rel_start=99999.0)
                    if safe_s + 2.0 < m.start < c_end - 0.15
                ]
                if tail_markers:
                    safe_e = min(c_end, tail_markers[0].start - SPEECH_SAFETY_MARGIN)
        if safe_e > safe_s + 1.5:
            return _format_prediction_row(
                ev=ev,
                status="present",
                start=safe_s,
                end=safe_e,
                core_range=(safe_s, safe_e),
                full_range=(safe_s, safe_e),
                tier="L1+L3-m4b-fallback" if ev.is_m4b else "L1-acoustic",
                reason="l1-outro-template-verified",
                extra={"l1ClusterId": l1_cluster_id, "l1Similarity": round(l1_sim, 4)},
            )

    # 5. Explicit `none` check
    is_none, none_reason = classify_explicit_none(
        kind="outro",
        chapter_title=ev.chapter_title,
        chapter_start=c_start,
        chapter_end=c_end,
        words=words,
        book_title=ev.book_title,
        l1_max_similarity=l1_sim,
        album_has_kind_rules=bool(outro_rules),
    )
    if is_none:
        return _format_prediction_row(
            ev=ev, status="none", start=None, end=None, tier="L3-none-detector", reason=none_reason
        )

    return _format_prediction_row(
        ev=ev, status="unresolved", start=None, end=None, tier="unresolved", reason=none_reason
    )


def _enforce_intro_invariants_and_format(
    ev: EdgeInputEvidence,
    res: IntroResolution,
    words: Sequence[WordSpan],
    tier: str,
    rule_id: Optional[str] = None,
) -> dict:
    """Final hard safety verification before emitting an intro prediction."""
    s, e = res.start, res.end
    # Hard Invariant 1: Never touch spoken chapter announcement (`cm.start`)!
    if res.chapter_marker is not None and e > res.chapter_marker.start - 0.08:
        e = round(max(s + 0.2, res.chapter_marker.start - SPEECH_SAFETY_MARGIN), 3)

    # Hard Invariant 2: Never cut mid-sentence! Fall back to `core_end` if `e` slices speech.
    if res.used_full_range and is_cut_mid_sentence(e, words):
        e = res.core_end

    extra = {"preservedColdOpen": res.preserved_cold_open, "usedFullPostIntroBlock": res.used_full_range}
    if rule_id:
        extra["ruleId"] = rule_id
    if res.chapter_marker is not None:
        extra["chapterMarkerProtected"] = {
            "text": res.chapter_marker.matched_text,
            "onset": round(res.chapter_marker.start, 3),
        }

    return _format_prediction_row(
        ev=ev,
        status="present",
        start=s,
        end=e,
        core_range=(res.core_start, res.core_end),
        full_range=(res.full_start, res.full_end),
        tier=tier,
        reason=res.reason,
        extra=extra,
    )


def _format_prediction_row(
    ev: EdgeInputEvidence,
    status: str,
    start: Optional[float],
    end: Optional[float],
    tier: str,
    reason: str,
    core_range: Optional[Tuple[float, float]] = None,
    full_range: Optional[Tuple[float, float]] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Format prediction row compatible with BOTH `@gold-env` evaluator AND `RecognitionEvaluation.js`."""
    row: Dict[str, Any] = {
        "bookId": ev.book_id,
        "unitId": ev.unit_id,
        "chapterId": ev.chapter_id,
        "title": ev.chapter_title,
        "kind": ev.kind,
        "assetRevision": ev.asset_revision,
        "chapterStart": round(ev.chapter_start, 6),
        "chapterEnd": round(ev.chapter_end, 6),
        "status": status,
        "tier": tier,
        "reason": reason,
    }
    if status == "present" and start is not None and end is not None:
        s_val = max(ev.chapter_start, round(float(start), 4))
        e_val = min(ev.chapter_end, round(float(end), 4))
        row["range"] = {"start": s_val, "end": e_val}
        row["start"] = s_val
        row["end"] = e_val
        if core_range is not None:
            row["coreRange"] = [max(ev.chapter_start, round(float(core_range[0]), 4)), min(ev.chapter_end, round(float(core_range[1]), 4))]
        if full_range is not None:
            row["fullRange"] = [max(ev.chapter_start, round(float(full_range[0]), 4)), min(ev.chapter_end, round(float(full_range[1]), 4))]
    if extra:
        row["evidence"] = extra
    return row
