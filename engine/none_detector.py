"""Explicit `none` Detector for Audiobook Edges without Intro/Outro.

Classifies an edge as `none` (rather than leaving it `unresolved`) when:
1. Bonus / theme-music-only short chapter (e.g. `诡秘之主0000-转运仪式主题音乐《灰雾之上》`), where skipping
   music would erase the chapter's primary content.
2. `intro`: Opening audio starts directly with a spoken chapter announcement (`第X集` / `最终章`, e.g.
   《宿命之环》 009 & 010, 《深夜书屋》 0149, 1523, 1564) or coherent story narrative (`>= 15` Hanzi
   chars within the first 25s, zero studio/welcome/credit/promo signals, zero L1 template match).
3. `outro`: Closing audio (`last 35-60s`) contains continuous coherent story narrative right up to
   the end (`>= 15` Hanzi chars, zero closing/sign-off/credit/promo signals, zero L1 template match,
   e.g. 《宿命之环》 outros, 《诡秘之主》 outros, 《不让江山》 000 楔子 outro).
"""

from __future__ import annotations

import re
from typing import Optional, Sequence, Tuple

from .text_norm import WordSpan, detect_chapter_markers, plain_chars, simplify

# Signals that prevent automatic `none` classification unless already resolved by a rule
SUSPICIOUS_INTRO_CUES = (
    "欢迎收听",
    "您正在收听",
    "联合出品",
    "独家出品",
    "有声小说",
    "有声剧",
    "多人剧",
    "声工场",
    "声工厂",
    "喜马拉雅",
    "阅文集团",
    "起点听书",
    "为您播讲",
    "点击订阅",
    "点个订阅",
    "听友群",
)

SUSPICIOUS_OUTRO_CUES = (
    "播讲完毕",
    "拨抢完毕",
    "感谢收听",
    "感谢您的收听",
    "下集再见",
    "下期再见",
    "下集见",
    "故事先讲到这",
    "个人主页",
    "搜索大斌",
    "搜索大兵",
    "新书上架",
    "上新书了",
    "订阅收听这张专辑",
    "欢迎收听",
)

MUSIC_CHAPTER_TITLE_RE = re.compile(r"主题(?:音乐|曲)|纯音乐|片头曲|片尾曲|\bost\b|\bbgm\b", re.IGNORECASE)


def is_bonus_music_chapter(
    chapter_title: str,
    chapter_duration: float,
    words: Sequence[WordSpan],
) -> bool:
    """Detect short standalone theme-music / OST tracks (e.g. `转运仪式主题音乐《灰雾之上》`)."""
    t_norm = simplify(chapter_title or "")
    if MUSIC_CHAPTER_TITLE_RE.search(t_norm) and chapter_duration <= 240.0:
        return True
    # Also if a short track (<120s) has almost zero recognized Hanzi speech (<6 chars total)
    if chapter_duration <= 120.0:
        han_count = len([c for c in plain_chars("".join(w.text for w in words)) if "\u4e00" <= c <= "\u9fff"])
        if han_count < 6:
            return True
    return False


def classify_explicit_none(
    kind: str,
    chapter_title: str,
    chapter_start: float,
    chapter_end: float,
    words: Sequence[WordSpan],
    book_title: Optional[str] = None,
    l1_max_similarity: float = 0.0,
    album_has_kind_rules: bool = True,
) -> Tuple[bool, str]:
    """Return `(is_none, reason)` when an unmatched edge is provably pure body or bonus music."""
    chapter_dur = chapter_end - chapter_start

    # 1. Bonus music / OST track protection
    if is_bonus_music_chapter(chapter_title, chapter_dur, words):
        return True, "bonus-theme-music-track-preserved"

    # Never declare `none` if L1 acoustic template similarity is strongly elevated
    if l1_max_similarity >= 0.80:
        return False, "l1-similarity-elevated"

    in_chapter_words = [
        w for w in words if w.start >= chapter_start - 0.10 and w.end <= chapter_end + 0.35
    ]
    if not in_chapter_words:
        return False, "empty-transcript-cannot-prove-none"

    if kind == "intro":
        head_words = [w for w in in_chapter_words if w.start <= chapter_start + 35.0]
        head_text = simplify("".join(w.text for w in head_words))
        head_plain = plain_chars(head_text)

        if any(cue in head_text or cue in head_plain for cue in SUSPICIOUS_INTRO_CUES):
            return False, "contains-suspicious-intro-cue"

        # Case A: Chapter starts directly with spoken chapter announcement (`第九百二十一集`, `最终章`, `一百四十九集`)
        markers = detect_chapter_markers(in_chapter_words, book_title=book_title, min_word_index=0, max_rel_start=8.0)
        if markers and markers[0].rel_start <= 6.5 and len(head_plain) >= 12:
            return True, f"starts-directly-with-chapter-marker:{markers[0].matched_text}"

        # Case B: Coherent opening story speech starting within the first 8s with >= 18 chars
        if head_words and (head_words[0].start - chapter_start) <= 8.0 and len(head_plain) >= 18:
            return True, "coherent-opening-story-body"

        return False, "insufficient-opening-body-evidence"

    # kind == "outro"
    tail_words = [w for w in in_chapter_words if w.end >= chapter_end - 45.0]
    tail_text = simplify("".join(w.text for w in tail_words))
    tail_plain = plain_chars(tail_text)

    if any(cue in tail_text or cue in tail_plain for cue in SUSPICIOUS_OUTRO_CUES):
        return False, "contains-suspicious-outro-cue"

    # Verify coherent narrative speech reaches near the end of the chapter (within last 15s, >=15 chars)
    last_word_gap_to_end = chapter_end - tail_words[-1].end if tail_words else 999.0
    if len(tail_plain) >= 15 and last_word_gap_to_end <= 16.0:
        return True, "coherent-closing-story-body"

    # Some dramatic chapters end with a slightly longer atmospheric fade (<24s, or <48s on intro-only albums)
    if len(tail_plain) >= 20 and last_word_gap_to_end <= 24.0:
        return True, "coherent-closing-story-body-with-fade"

    if not album_has_kind_rules and len(tail_plain) >= 12 and last_word_gap_to_end <= 48.0:
        return True, "intro-only-album-coherent-closing-body"

    return False, "insufficient-closing-body-evidence"
