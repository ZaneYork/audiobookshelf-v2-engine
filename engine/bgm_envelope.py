"""BGM / Non-Speech Envelope Snapping, Post-Intro Tagline/Promo Handler & Safety Guards.

Enforces User-Confirmed Product & Boundary Rules:
1. Preserve chapter announcements ('第X集/章', spoken titles): stop >=0.15s BEFORE chapter marker.
2. Post-intro character taglines / subscription promos:
   - If cleanly and completely bounded (before explicit chapter announcement or explicit promo
     closing + >=1.1s pause), skip the entire non-body block `[0.0 .. block_end]`.
   - Otherwise NEVER cut mid-sentence: fall back to confirmed studio intro `[0.0 .. studio_end]`.
3. Full BGM / non-speech envelope:
   - Intro starts at `chapter.start` (`0.0s` relative) unless genuine cold-open story precedes it,
     and extends across trailing intro BGM up to `speech_onset - 0.15s`.
   - Outro extends all the way to `chapter.end` (`0.0s` residual BGM) when no story narrative
     resumes afterward.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .anchor_dsl import AnchorHit
from .text_norm import (
    ChapterMarkerHit,
    WordSpan,
    clean_book_title_core,
    detect_chapter_markers,
    plain_chars,
    simplify,
)

SPEECH_SAFETY_MARGIN = 0.15  # Stop 0.15s before chapter announcement / story onset

# Explicit subscription / new-book promo cues
PROMO_KEYWORDS = (
    "点个订阅",
    "点击订阅",
    "点订阅",
    "欢迎订阅",
    "订阅收听",
    "新书上架",
    "上新书了",
    "这本新书",
    "个人主页",
    "评论区置顶",
    "评论区抽",
    "月卡",
    "扮演者",
    "搜索不让江山",
    "搜索大斌",
    "搜索大兵",
    "这张专辑",
    "点击我的头像",
)

PROMO_CLOSING_RE = re.compile(
    r"(?:订阅收听这张专辑|别忘了点个订阅[哦吧呀]?|请大家点个订阅[吧哦呀]?|欢迎订阅|收听精彩内容|下集见|感谢收听)"
)

GREETING_TAGLINE_CLOSING_RE = re.compile(
    r"(?:你们好[啊呀吗]?|大家好[啊呀]?|听听看[吗吧]|好听吗|点个订阅[吧哦呀])$"
)

PRE_INTRO_GREETING_RE = re.compile(
    r"^(?:早上好|上午好|下午好|晚上好|大家好|各位好|哈喽|嗨)"
)

# Post-story standalone promo onset patterns (when an episode replaces/extends standard outro with a new-book ad)
TAIL_PROMO_ONSET_PATTERNS = (
    re.compile(r"新书上架了?"),
    re.compile(r"上新书了各位"),
    re.compile(r"各位亲爱的听(?:众|友)朋友们"),
    re.compile(r"纵横中文网霸王作品"),
)


@dataclass(frozen=True)
class IntroResolution:
    ok: bool
    start: float            # Source-time start
    end: float              # Source-time end
    core_start: float       # Studio-only range start
    core_end: float         # Studio-only range end (including trailing BGM if no tagline)
    full_start: float       # Including bounded post-intro tagline/promo if present
    full_end: float         # Including bounded post-intro tagline/promo if present
    used_full_range: bool
    preserved_cold_open: bool
    chapter_marker: Optional[ChapterMarkerHit]
    reason: str


@dataclass(frozen=True)
class OutroResolution:
    ok: bool
    start: float            # Source-time start
    end: float              # Always == chapter_end when standard/drifted outro (0.0s residual BGM)
    anchor_start: float
    anchor_end: float
    reason: str


def _has_promo_cues(text: str) -> bool:
    s = simplify(text)
    return any(kw in s for kw in PROMO_KEYWORDS)


def _vad_speech_in_interval(
    vad_segments: Sequence[dict],
    t_start: float,
    t_end: float,
    min_dur: float = 0.35,
) -> List[Tuple[float, float]]:
    """Return VAD speech intervals overlapping `[t_start, t_end]` with overlap >= `min_dur`."""
    out: List[Tuple[float, float]] = []
    if t_end <= t_start:
        return out
    for seg in vad_segments or ():
        s = float(seg.get("start", 0.0))
        e = float(seg.get("end", 0.0))
        ov_s = max(t_start, s)
        ov_e = min(t_end, e)
        if ov_e - ov_s >= min_dur:
            out.append((ov_s, ov_e))
    return out


def is_cut_mid_sentence(
    cut_time: float,
    words: Sequence[WordSpan],
    vad_segments: Sequence[dict] = (),
) -> bool:
    """Verify `cut_time` does NOT slice inside a word or across a tight (<0.18s) intra-clause gap."""
    for i, w in enumerate(words):
        # Directly inside a recognized word (with 0.03s tolerance)
        if w.start + 0.03 < cut_time < w.end - 0.03:
            return True
        # Tightly between two consecutive rapid syllables (<0.18s gap)
        if i + 1 < len(words):
            nxt = words[i + 1]
            if w.end <= cut_time <= nxt.start and (nxt.start - w.end) < 0.18:
                return True
    return False


def snap_cut_before_onset(
    after_word_end: float,
    next_speech_onset: float,
    vad_segments: Sequence[dict] = (),
    margin: float = SPEECH_SAFETY_MARGIN,
    max_bgm_bridge: float = 14.0,
) -> float:
    """Compute intro end timestamp covering trailing BGM up to `next_speech_onset - margin`.

    Checks VAD segments so if unaligned speech began earlier than `next_speech_onset` (after a
    clear pause following `after_word_end`), we stop `margin` before the earliest speech onset!
    """
    gap = next_speech_onset - after_word_end
    if gap <= 0.04:
        return after_word_end

    # Also ensure we don't slice inside a VAD utterance span covering `after_word_end` or `next_speech_onset`
    eff_after = after_word_end
    eff_onset = next_speech_onset
    for seg in vad_segments or ():
        vs, ve = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        # If VAD extends slightly past ASR `after_word_end` (<0.45s syllable release tail!), wait for release tail to finish!
        if vs <= after_word_end + 0.05 and after_word_end < ve <= after_word_end + 0.45 and ve < next_speech_onset - 0.08:
            eff_after = max(eff_after, ve)
        # If VAD starts slightly before ASR `next_speech_onset` (<0.35s syllable breath/consonant onset!), back off before `vs`!
        if next_speech_onset - 0.35 <= vs < next_speech_onset and ve >= next_speech_onset - 0.05 and vs > eff_after + 0.08:
            eff_onset = min(eff_onset, vs)

    if eff_onset - eff_after > max_bgm_bridge and vad_segments:
        for vs, ve in _vad_speech_in_interval(vad_segments, eff_after + 1.0, eff_onset, min_dur=0.6):
            if vs > eff_after + 1.0:
                eff_onset = min(eff_onset, vs)
                break

    if eff_onset <= eff_after:
        return 0.5 * (after_word_end + next_speech_onset)

    if eff_onset - eff_after <= 2.0 * margin:
        return 0.5 * (eff_after + eff_onset)

    return max(eff_after, eff_onset - margin)


def resolve_intro_start(
    chapter_start: float,
    hit: AnchorHit,
    words: Sequence[WordSpan],
    has_chapter_marker_after_hit: bool,
    vad_segments: Sequence[dict] = (),
) -> Tuple[float, bool, str]:
    """Determine whether intro starts at `chapter_start` (`0.0s` rel) or preserves cold-open story."""
    # Words strictly inside this chapter (`rel_start >= -0.05`) before `hit.first_word`
    pre_words = [w for w in words[: hit.first_word] if w.start >= chapter_start - 0.05]
    pre_plain = plain_chars("".join(w.text for w in pre_words))

    if len(pre_plain) <= 2:
        return chapter_start, False, "snap-to-chapter-start-bgm"

    pre_span = pre_words[-1].end - pre_words[0].start
    pre_lead = hit.start - chapter_start

    # 1. Explicit greeting prefix (e.g. '下午好 欢迎收听...')
    if PRE_INTRO_GREETING_RE.search(pre_plain) and len(pre_plain) <= 10:
        return chapter_start, False, "include-pre-intro-greeting"

    # 2. Explicit character subscription/promo skit before `欢迎收听` (e.g. 不让江山 000 楔子 `我叫李丢丢...点个订阅哦 欢迎收听...`)
    if _has_promo_cues("".join(w.text for w in pre_words)) and pre_lead <= 26.0:
        return chapter_start, False, "include-pre-intro-promo-skit"

    # 3. Short 1-sentence character skit over opening BGM when spoken chapter announcement `第X集`
    #    still comes AFTER the studio intro (e.g. 诡秘之主 1963 `你居然让高贵的血族做这种事 哼 欢迎收听... 第一千九百六十三集`)
    if has_chapter_marker_after_hit and pre_span <= 8.5 and len(pre_plain) <= 22 and pre_lead <= 14.0:
        return chapter_start, False, "include-pre-intro-character-skit"

    # Otherwise: Genuine Cold-Open Story Speech precedes `欢迎收听`! Preserve it!
    safe_start = max(pre_words[-1].end + 0.12, hit.start - SPEECH_SAFETY_MARGIN)
    return safe_start, True, "preserve-cold-open-story"


def resolve_intro_from_anchor(
    chapter_start: float,
    chapter_end: float,
    hit: AnchorHit,
    words: Sequence[WordSpan],
    book_title: Optional[str] = None,
    vad_segments: Sequence[dict] = (),
    l1_hint_end: Optional[float] = None,
) -> IntroResolution:
    """Resolve exact `[start, end]`, `coreRange`, and `fullRange` for an intro anchor match."""
    chapter_dur = chapter_end - chapter_start
    # Detect all spoken chapter announcements strictly AFTER the studio anchor's last word
    markers = detect_chapter_markers(
        words,
        book_title=book_title,
        min_word_index=hit.last_word + 1,
        max_rel_start=min(155.0, chapter_dur * 0.48),
    )
    first_marker = markers[0] if markers else None

    intro_start, preserved_cold_open, start_reason = resolve_intro_start(
        chapter_start=chapter_start,
        hit=hit,
        words=words,
        has_chapter_marker_after_hit=(first_marker is not None),
        vad_segments=vad_segments,
    )

    # Next word immediately following the studio intro anchor
    next_idx = hit.last_word + 1
    studio_word_end = max(chapter_start + 0.2, hit.end)

    # Compute `core_end` (studio intro + its trailing BGM before next speech onset)
    if next_idx < len(words):
        next_w_onset = words[next_idx].start
        core_end = snap_cut_before_onset(studio_word_end, next_w_onset, vad_segments=vad_segments)
    elif l1_hint_end is not None and l1_hint_end > studio_word_end:
        core_end = min(chapter_end - 10.0, l1_hint_end)
    else:
        core_end = studio_word_end

    # Ensure `core_end` never crosses `first_marker`
    if first_marker is not None:
        core_end = min(core_end, max(studio_word_end, first_marker.start - SPEECH_SAFETY_MARGIN))

    # Check if L1 acoustic template extends across BGM slightly further than `studio_word_end` when
    # there are no intermediate words before `first_marker`
    if (
        l1_hint_end is not None
        and (first_marker is None or l1_hint_end <= first_marker.start - 0.12)
        and (next_idx >= len(words) or l1_hint_end <= words[next_idx].start - 0.12)
    ):
        core_end = max(core_end, l1_hint_end)

    full_end = core_end
    used_full = False
    end_reason = "studio-intro-with-bgm"

    # Check for Post-Intro Character Tagline or Voice-Actor/Author Subscription Promo!
    if first_marker is not None and first_marker.word_index > hit.last_word + 1:
        mid_words = words[hit.last_word + 1 : first_marker.word_index]
        mid_text = "".join(w.text for w in mid_words)
        mid_plain = plain_chars(mid_text)
        mid_dur = mid_words[-1].end - mid_words[0].start
        gap_to_marker = first_marker.start - mid_words[-1].end

        is_short_tagline = (
            (mid_dur <= 34.0 and len(mid_plain) <= 95)
            if first_marker.kind == "numeric"
            else (mid_dur <= 18.5 and len(mid_plain) <= 45)
        )
        is_bounded_promo = (mid_dur <= 135.0 and _has_promo_cues(mid_text))

        if (is_short_tagline or is_bounded_promo) and gap_to_marker >= 0.12:
            cand_full_end = snap_cut_before_onset(
                mid_words[-1].end, first_marker.start, vad_segments=vad_segments
            )
            if not is_cut_mid_sentence(cand_full_end, words, vad_segments):
                full_end = cand_full_end
                used_full = True
                end_reason = (
                    "studio-plus-bounded-promo-before-chapter"
                    if is_bounded_promo
                    else "studio-plus-bounded-tagline-before-chapter"
                )
    elif first_marker is None and next_idx < len(words):
        # No spoken `第X集` detected (e.g. ASR missed `第二集` over BGM in 宿命之环 002, or unnumbered chapter):
        # Check if a short tagline/promo immediately follows `studio_word_end` AND ends at a
        # clear sentence-closing phrase + >= 1.15s prosodic pause!
        # Scan pauses >= 1.15s within 18s (for tagline) or 130s (for explicit promo closing)
        for k in range(next_idx, len(words) - 1):
            sub_ws = words[next_idx : k + 1]
            sub_dur = sub_ws[-1].end - sub_ws[0].start
            if sub_dur > 132.0:
                break
            pause_after = words[k + 1].start - words[k].end
            if pause_after < 1.15:
                continue
            sub_text = "".join(w.text for w in sub_ws)
            sub_plain = plain_chars(sub_text)
            is_clean_tagline = (
                sub_dur <= 9.0
                and len(sub_plain) <= 24
                and (sub_ws[0].start - studio_word_end) <= 2.5
                and bool(GREETING_TAGLINE_CLOSING_RE.search(sub_plain))
            )
            is_clean_promo = (
                _has_promo_cues(sub_text)
                and bool(PROMO_CLOSING_RE.search(simplify(sub_text[-18:])))
            )
            if is_clean_tagline or is_clean_promo:
                cand_full_end = snap_cut_before_onset(
                    words[k].end, words[k + 1].start, vad_segments=vad_segments
                )
                if not is_cut_mid_sentence(cand_full_end, words, vad_segments):
                    full_end = cand_full_end
                    used_full = True
                    end_reason = "studio-plus-pause-bounded-post-block"
                break

    chosen_end = full_end if used_full else core_end
    # Final safety clamp: never exceed 48% of chapter or leave <10s of body
    if chosen_end <= intro_start or (chapter_end - chosen_end) < 10.0 or (chosen_end - chapter_start) > max(145.0, chapter_dur * 0.45):
        return IntroResolution(
            ok=False,
            start=intro_start,
            end=chosen_end,
            core_start=intro_start,
            core_end=core_end,
            full_start=intro_start,
            full_end=full_end,
            used_full_range=False,
            preserved_cold_open=preserved_cold_open,
            chapter_marker=first_marker,
            reason="intro-exceeds-safe-chapter-proportion",
        )

    return IntroResolution(
        ok=True,
        start=round(intro_start, 3),
        end=round(chosen_end, 3),
        core_start=round(intro_start, 3),
        core_end=round(core_end, 3),
        full_start=round(intro_start, 3),
        full_end=round(full_end, 3),
        used_full_range=used_full,
        preserved_cold_open=preserved_cold_open,
        chapter_marker=first_marker,
        reason=f"{start_reason}+{end_reason}",
    )


def _story_resumes_after_outro(
    hit: AnchorHit,
    words: Sequence[WordSpan],
    chapter_end: float,
    allow_m4b_drift: bool = False,
) -> bool:
    """Return True if genuine story narrative resumes AFTER `hit` (preventing false early cuts!)."""
    after_words = [w for w in words[hit.last_word + 1 :] if w.start < chapter_end]
    if not after_words:
        return False
    after_text = simplify("".join(w.text for w in after_words))
    after_plain = plain_chars(after_text)
    rem_seconds = chapter_end - hit.end

    # If remaining time to `chapter.end` is short (<= 11.5s) and `hit` is near the end (`<= 22s`),
    # short trailing credit words or BGM vocal hallucinations are part of the outro tail!
    if rem_seconds <= 11.5 and (chapter_end - hit.start) <= 22.0:
        # Unless another explicit `播讲完毕` occurs LATER (like 不让江山 1768 false hit at 509.87s vs real at 527.39s!)
        if "播讲完毕" in after_plain or "拨抢完毕" in after_plain or "故事先讲到这" in after_plain:
            return True
        return False

    # If post-outro tail is an explicit cross-book promo (`新书上架`, `点个订阅`, `喜马拉雅`, `搜索`), it's non-body promo!
    if _has_promo_cues(after_text):
        return False

    # If M4B cross-chapter drift is active and the tail contains `欢迎收听...` (next chapter's drifted opening!),
    # verify NO `第X集` + story starts BEFORE `chapter_end`!
    if allow_m4b_drift and ("欢迎收听" in after_plain or "喜马拉雅" in after_plain or "联合出品" in after_plain):
        # Check if next chapter's `第X集` + story ALSO drifted before `chapter_end`!
        tail_markers = detect_chapter_markers(words, min_word_index=hit.last_word + 1, max_rel_start=99999.0)
        in_chapter_markers = [m for m in tail_markers if m.start < chapter_end - 0.5]
        if in_chapter_markers:
            return True
        return False

    # If substantial speech (> 14 chars over > 6s) follows without any credit/promo/drift keywords, story resumed!
    if len(after_plain) > 14 and (after_words[-1].end - after_words[0].start) > 5.0:
        return True

    return False


def resolve_outro_from_anchor(
    chapter_start: float,
    chapter_end: float,
    hit: AnchorHit,
    words: Sequence[WordSpan],
    allow_m4b_drift: bool = False,
    l1_hint_start: Optional[float] = None,
    vad_segments: Sequence[dict] = (),
) -> OutroResolution:
    """Resolve exact `[start, chapter_end]` for an outro anchor match (`0.0s` residual BGM!)."""
    if hit.start >= chapter_end - 0.15:
        return OutroResolution(
            ok=False,
            start=chapter_end,
            end=chapter_end,
            anchor_start=hit.start,
            anchor_end=hit.end,
            reason="outro-onset-after-chapter-end",
        )

    if _story_resumes_after_outro(hit, words, chapter_end, allow_m4b_drift=allow_m4b_drift):
        return OutroResolution(
            ok=False,
            start=hit.start,
            end=chapter_end,
            anchor_start=hit.start,
            anchor_end=hit.end,
            reason="story-narrative-resumes-after-candidate",
        )

    # Snap `outro.start` cleanly into the pause between the last story word and `hit.start` (respecting VAD!)
    eff_hit_onset = hit.start
    for seg in vad_segments or ():
        vs, ve = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        if hit.start - 0.45 <= vs < hit.start and ve >= hit.start - 0.02:
            eff_hit_onset = min(eff_hit_onset, vs)

    prev_words = [w for w in words[: hit.first_word] if w.end <= hit.start + 0.05]
    if prev_words:
        last_story_end = prev_words[-1].end
        for seg in vad_segments or ():
            vs, ve = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
            if vs <= last_story_end + 0.05 and last_story_end < ve <= last_story_end + 0.40 and ve < eff_hit_onset - 0.05:
                last_story_end = max(last_story_end, ve)
        gap = eff_hit_onset - last_story_end
        if gap >= 0.30:
            outro_start = eff_hit_onset - min(0.18, gap * 0.45)
        elif gap > 0.0:
            outro_start = 0.5 * (last_story_end + eff_hit_onset)
        else:
            outro_start = hit.start
        if l1_hint_start is not None and last_story_end + 0.12 <= l1_hint_start <= outro_start:
            outro_start = l1_hint_start
    else:
        outro_start = max(chapter_start + 10.0, l1_hint_start if l1_hint_start is not None else eff_hit_onset - 0.15)

    if (outro_start - chapter_start) < 10.0 or (chapter_end - outro_start) > max(155.0, (chapter_end - chapter_start) * 0.35):
        return OutroResolution(
            ok=False,
            start=outro_start,
            end=chapter_end,
            anchor_start=hit.start,
            anchor_end=hit.end,
            reason="outro-exceeds-safe-chapter-proportion",
        )

    return OutroResolution(
        ok=True,
        start=round(outro_start, 3),
        end=round(chapter_end, 3),
        anchor_start=round(hit.start, 3),
        anchor_end=round(hit.end, 3),
        reason="outro-extended-to-chapter-end",
    )


def detect_standalone_tail_promo(
    chapter_start: float,
    chapter_end: float,
    words: Sequence[WordSpan],
    vad_segments: Sequence[dict] = (),
) -> Optional[OutroResolution]:
    """Detect post-story new-book promotional outros (e.g. 大魏 Ep 1039 / 深夜书屋 Ep 1564 最终章)
    when `本集播讲完毕` was either replaced by or immediately precedes a long author promo.
    """
    if not words:
        return None
    tail_text = simplify("".join(w.text for w in words))
    if not _has_promo_cues(tail_text):
        return None
    # Require a clear closing CTA near the end of the chapter so a passing story mention never triggers!
    last_30_text = simplify("".join(w.text for w in words if w.start >= chapter_end - 35.0))
    if not PROMO_CLOSING_RE.search(last_30_text) and "订阅" not in last_30_text:
        return None

    # Build character -> word map to locate earliest promo onset (`新书上架`, `上新书了各位...`, etc.)
    chars: List[str] = []
    c2w: List[int] = []
    for list_idx, w in enumerate(words):
        for ch in plain_chars(w.text):
            chars.append(ch)
            c2w.append(list_idx)
    full_plain = "".join(chars)

    earliest_w_idx: Optional[int] = None
    for pat in TAIL_PROMO_ONSET_PATTERNS:
        m = pat.search(full_plain)
        if m:
            w_idx = c2w[m.start()]
            if earliest_w_idx is None or w_idx < earliest_w_idx:
                earliest_w_idx = w_idx

    if earliest_w_idx is None:
        return None

    # Check if `本集播讲完毕` / `感谢收听` precedes `earliest_w_idx` within 14s after a pause
    onset_idx = earliest_w_idx
    for k in range(max(1, earliest_w_idx - 25), earliest_w_idx):
        if words[k].start < words[earliest_w_idx].start - 14.0:
            continue
        gap_before = words[k].start - words[k - 1].end
        sub_p = plain_chars("".join(w.text for w in words[k : earliest_w_idx]))
        if gap_before >= 0.65 and any(x in sub_p for x in ("本集播讲完毕", "播讲完毕", "感谢收听")):
            onset_idx = k
            break

    # Snap `eff_onset` before any enclosing/leading Silero VAD segment so initial consonants (e.g. `x-` in `新`) are never clipped!
    promo_word_start = words[onset_idx].start
    eff_onset = promo_word_start
    for seg in vad_segments or ():
        vs, ve = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        if promo_word_start - 0.50 <= vs < promo_word_start and ve >= promo_word_start - 0.02:
            eff_onset = min(eff_onset, vs)

    if onset_idx > 0:
        prev_end = words[onset_idx - 1].end
        for seg in vad_segments or ():
            vs, ve = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
            if vs <= prev_end + 0.05 and prev_end < ve <= prev_end + 0.45 and ve < eff_onset - 0.05:
                prev_end = max(prev_end, ve)
        gap = eff_onset - prev_end
        if gap >= 0.30:
            onset_t = eff_onset - min(0.15, gap * 0.45)
        elif gap > 0.0:
            onset_t = 0.5 * (prev_end + eff_onset)
        else:
            onset_t = promo_word_start
    else:
        # Window started already inside the promo! Use window's earliest speech if window is >=90s,
        # otherwise return None so pipeline requests a wider ASR fallback window!
        if (chapter_end - words[0].start) < 85.0:
            return None
        onset_t = eff_onset - 0.12

    if (onset_t - chapter_start) < 20.0 or (chapter_end - onset_t) > 165.0:
        return None

    return OutroResolution(
        ok=True,
        start=round(onset_t, 3),
        end=round(chapter_end, 3),
        anchor_start=round(words[onset_idx].start, 3),
        anchor_end=round(words[-1].end, 3),
        reason="standalone-tail-book-promo-to-chapter-end",
    )
