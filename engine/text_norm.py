"""Text normalization, pinyin syllable extraction, and chapter announcement detection."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Iterable, List, Optional, Sequence, Set, Tuple

from pypinyin import Style, pinyin as pypinyin_call

# Comprehensive Traditional -> Simplified mapping covering common audiobook credits & titles
TRAD_TO_SIMP = str.maketrans({
    "歡": "欢", "迎": "迎", "聽": "听", "馬": "马", "團": "团", "聯": "联", "劇": "剧",
    "書": "书", "聲": "声", "為": "为", "爲": "为", "閱": "阅", "間": "间", "謝": "谢",
    "錄": "录", "來": "来", "這": "这", "見": "见", "後": "后", "國": "国", "風": "风",
    "員": "员", "無": "无", "說": "说", "節": "节", "體": "体", "學": "学", "樂": "乐",
    "換": "换", "賣": "卖", "製": "制", "從": "从", "氣": "气", "龍": "龙", "聖": "圣",
    "電": "电", "開": "开", "讀": "读", "轉": "转", "講": "讲", "發": "发", "訂": "订",
    "線": "线", "戲": "戏", "幾": "几", "級": "级", "亞": "亚", "長": "长", "門": "门",
    "問": "问", "專": "专", "輯": "辑", "頂": "顶", "頭": "头", "頁": "页", "評": "评",
    "論": "论", "區": "区", "點": "点", "擊": "击", "個": "个", "們": "们", "親": "亲",
    "愛": "爱", "潛": "潜", "烏": "乌", "賊": "贼", "廠": "厂", "環": "环", "詭": "诡",
    "秘": "秘", "懸": "悬", "靈": "灵", "異": "异", "純": "纯", "潔": "洁", "傳": "传",
    "熱": "热", "縱": "纵", "橫": "横", "網": "网", "畢": "毕", "內": "内", "請": "请",
    "遠": "远", "隊": "队", "麥": "麦", "瘋": "疯",
    "楓": "枫", "萬": "万", "億": "亿", "兩": "两", "終": "终", "賬": "账", "繼": "继",
    "禮": "礼", "贊": "赞", "關": "关", "注": "注", "費": "费", "會": "会", "場": "场",
})

DIGITS_ZH = "零一二三四五六七八九"
HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
ALNUM_OR_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9]")
SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")


@dataclass(frozen=True)
class WordSpan:
    """Uniform word/token span in both source-time and chapter-relative seconds."""
    index: int
    text: str
    start: float      # Absolute source-time start (seconds)
    end: float        # Absolute source-time end (seconds)
    rel_start: float  # Relative to chapter.start (can be <0 for cross-boundary pre-window)
    rel_end: float    # Relative to chapter.start


@dataclass(frozen=True)
class ChapterMarkerHit:
    """Detected spoken chapter/episode announcement boundary."""
    word_index: int          # First word of chapter announcement (including title prefix if rolled back)
    marker_word_index: int   # First word of the numeric/special chapter marker itself
    end_word_index: int      # Last word of the numeric/special chapter marker itself
    start: float             # Absolute source-time start of word_index
    rel_start: float         # Relative start from chapter.start
    matched_text: str
    kind: str                # 'numeric' | 'special'


def strip_asr_tags(text: str) -> str:
    if not text:
        return ""
    return SENSEVOICE_TAG_RE.sub("", str(text))


def simplify(text: str) -> str:
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", strip_asr_tags(text)).lower()
    return norm.translate(TRAD_TO_SIMP)


def plain_chars(text: str, digits_to_zh: bool = True) -> str:
    """Normalize text to simplified Hanzi + lowercase ASCII letters + optional Chinese digits."""
    s = simplify(text)
    out: List[str] = []
    for ch in s:
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            out.append("零" if ch == "〇" else ch)
        elif "0" <= ch <= "9":
            out.append(DIGITS_ZH[ ord(ch) - 48 ] if digits_to_zh else ch)
        elif "a" <= ch <= "z":
            out.append(ch)
    return "".join(out)


def normalize_syllable(syl: str) -> str:
    s = unicodedata.normalize("NFD", str(syl).lower().replace("u:", "v").replace("ü", "v"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[1-5]$", "", s)
    return re.sub(r"[^a-zv]", "", s)


def char_syllables(ch: str) -> List[str]:
    """Return all valid tone-free pinyin syllables (heteronyms included) for a single character."""
    ch_norm = plain_chars(ch, digits_to_zh=True)
    if not ch_norm:
        return []
    c = ch_norm[0]
    if "a" <= c <= "z":
        return [c]
    res = pypinyin_call(c, style=Style.NORMAL, heteronym=True, errors="ignore")
    if not res or not res[0]:
        return []
    seen: List[str] = []
    for raw in res[0]:
        ns = normalize_syllable(raw)
        if ns and ns not in seen:
            seen.append(ns)
    return seen


def text_to_syllables(text: str) -> List[str]:
    """Convert arbitrary Chinese/alphanumeric text into primary contextualized pinyin syllables."""
    s = simplify(text)
    tokens: List[str] = []
    # Split into runs of Hanzi, digits, or ASCII words
    for m in re.finditer(r"[\u3400-\u4dbf\u4e00-\u9fff〇]+|[0-9]+|[a-z]+", s):
        chunk = m.group(0)
        if chunk[0].isdigit():
            zh_digits = "".join(DIGITS_ZH[int(d)] for d in chunk)
            for item in pypinyin_call(zh_digits, style=Style.NORMAL, heteronym=False):
                if item and item[0]:
                    ns = normalize_syllable(item[0])
                    if ns:
                        tokens.append(ns)
        elif "a" <= chunk[0] <= "z":
            tokens.append(chunk)
        else:
            chunk_clean = chunk.replace("〇", "零")
            for item in pypinyin_call(chunk_clean, style=Style.NORMAL, heteronym=False):
                if item and item[0]:
                    ns = normalize_syllable(item[0])
                    if ns:
                        tokens.append(ns)
    return tokens


def normalize_transcript_words(transcript: dict, chapter_start: float) -> List[WordSpan]:
    """Normalize ASR transcript words into clean, monotonic source-time & chapter-relative spans."""
    if not transcript or not isinstance(transcript.get("words"), list):
        return []
    win_start = float(transcript.get("start", 0.0))
    is_book_abs = (
        transcript.get("timestampCoordinateSystem") == "book-absolute"
        or str(transcript.get("pipelineVersion", "")).startswith("local-asr-v2")
    )
    raw_words = transcript["words"]
    spans: List[WordSpan] = []
    out_idx = 0
    for w in raw_words:
        if not isinstance(w, dict):
            continue
        txt = strip_asr_tags(w.get("text") or w.get("word") or "").strip()
        if not txt:
            continue
        if is_book_abs or ("windowStart" in w and "start" in w and "end" in w):
            s = float(w["start"])
            e = float(w["end"])
        elif "sourceStart" in w and "sourceEnd" in w:
            s = float(w["sourceStart"])
            e = float(w["sourceEnd"])
        elif "source_start" in w and "source_end" in w:
            s = float(w["source_start"])
            e = float(w["source_end"])
        else:
            ws = float(w.get("start", 0.0))
            we = float(w.get("end", ws))
            if -0.20 <= ws < 0.0:
                ws = 0.0
            if we <= ws:
                we = ws + 0.04
            dur = float(transcript.get("duration", max(0.0, float(transcript.get("end", win_start)) - win_start)))
            if win_start > 200.0 and dur > 0.0 and ws >= win_start - 0.25 and ws > dur + 10.0:
                s, e = ws, we
            else:
                s, e = win_start + ws, win_start + we
        if e <= s:
            e = s + 0.04
        spans.append(
            WordSpan(
                index=out_idx,
                text=txt,
                start=s,
                end=e,
                rel_start=s - chapter_start,
                rel_end=e - chapter_start,
            )
        )
        out_idx += 1
    return spans


# Chinese numeral characters for episode numbers
ZH_NUM_CHARS = "零〇一二三四五六七八九十百千万两幺"

# Strict spoken chapter marker patterns on simplified plain text:
# 1) Explicit `第` + Chinese numerals + chapter unit (or common ASR homophone unit for 集/章)
EXPLICIT_DI_MARKER_RE = re.compile(
    rf"第[{ZH_NUM_CHARS}]{{1,9}}(?:[章节集回卷季部篇]|[级计起急几期])"
)
# 2) Phonetic-corrupted `第` (这/对/并/他/它/也/地) + Chinese numerals + chapter unit
CORRUPTED_DI_MARKER_RE = re.compile(
    rf"[这对并他它也地][{ZH_NUM_CHARS}]{{1,9}}(?:[章节集回卷季]|[级计起急几])"
)
# 3) Bare Chinese episode number (at start or after pause) + chapter unit
BARE_NUM_MARKER_RE = re.compile(
    rf"[{ZH_NUM_CHARS}]{{2,9}}(?:[章节集回卷]|[级计起急几])|[{ZH_NUM_CHARS}]{{1,3}}[章节集回]"
)
# Words that look like `第一...` in intros/promos and are NEVER chapter markers
FALSE_MARKER_FOLLOWERS = set("时间人次天名步眼代个位种流手年月日层楼线")

SPECIAL_CHAPTER_MARKERS = (
    "最终章",
    "最终账",
    "大结局",
    "番外篇",
    "番外",
    "楔子",
    "序章",
    "序言",
    "引子",
    "后记",
    "后继",
    "尾声",
)


def clean_book_title_core(book_title: Optional[str]) -> str:
    """Extract clean Chinese core title (e.g. '大魏读书人【仅10轨验收样本】' -> '大魏读书人')."""
    if not book_title:
        return ""
    t = simplify(book_title)
    t = re.sub(r"【[^】]*】|\[[^\]]*\]|\([^)]*\)|（[^）]*）", "", t)
    t = re.sub(r"\d+.*$", "", t).strip(" -_《》")
    return plain_chars(t)


def _syllable_seq_close(a: Sequence[str], b: Sequence[str], max_edits: int = 1) -> bool:
    if not a or not b or abs(len(a) - len(b)) > max_edits:
        return False
    # Levenshtein on syllable lists
    prev = list(range(len(b) + 1))
    for i, sa in enumerate(a):
        curr = [i + 1]
        for j, sb in enumerate(b):
            cost = 0 if sa == sb else 1
            curr.append(min(curr[-1] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1] <= max_edits


def detect_chapter_markers(
    words: Sequence[WordSpan],
    book_title: Optional[str] = None,
    min_word_index: int = 0,
    max_rel_start: float = 165.0,
) -> List[ChapterMarkerHit]:
    """Detect spoken chapter/episode announcements in an opening transcript window.

    Preserves spoken book-title prefixes when spoken immediately before the chapter number
    after a pause following the intro/promo (e.g., '[pause] 大魏读书人 第一集', '[pause] 深夜书屋 百日 番外').
    Never triggers on '第一时间', '第一人', etc.
    """
    if not words:
        return []

    # Build character-to-word index stream (using 0..len(words)-1 slice index!)
    chars: List[str] = []
    char_to_word: List[int] = []
    for list_idx, w in enumerate(words):
        p = plain_chars(w.text, digits_to_zh=True)
        for ch in p:
            chars.append(ch)
            char_to_word.append(list_idx)
    full_str = "".join(chars)
    if not full_str:
        return []

    def pause_before_word(w_idx: int) -> float:
        if w_idx <= 0:
            return 999.0
        return max(0.0, words[w_idx].start - words[w_idx - 1].end)

    title_core = clean_book_title_core(book_title)
    title_syls = text_to_syllables(title_core) if len(title_core) >= 3 else []

    candidates: List[ChapterMarkerHit] = []

    def maybe_rollback_title_prefix(marker_w_idx: int) -> int:
        """If book title is spoken right before the chapter marker after a pause, include it in body."""
        if not title_syls or marker_w_idx <= min_word_index:
            return marker_w_idx
        n_len = len(title_syls)
        # Search up to n_len + 4 words backward (within 9.5s before marker)
        lo = max(min_word_index, marker_w_idx - (n_len + 5))
        for cand_idx in range(lo, marker_w_idx):
            if words[marker_w_idx].start - words[cand_idx].start > 9.5:
                continue
            # Must have a clear pause (>=0.75s) before cand_idx so we don't eat '...有声小说宿命之环'
            if cand_idx > 0 and pause_before_word(cand_idx) < 0.75:
                continue
            span_text = "".join(w.text for w in words[cand_idx:marker_w_idx])
            span_syls = text_to_syllables(span_text)
            if len(span_syls) >= n_len and _syllable_seq_close(span_syls[:n_len], title_syls, max_edits=1):
                # Also ensure there wasn't a huge >4s music gap AFTER the title unless filler words bridge it
                if words[marker_w_idx].start - words[min(marker_w_idx - 1, cand_idx + n_len - 1)].end <= 4.0 or len(span_syls) > n_len:
                    return cand_idx
        return marker_w_idx

    # 1. Explicit `第...集/章`
    for m in EXPLICIT_DI_MARKER_RE.finditer(full_str):
        c_start, c_end = m.start(), m.end()
        w_idx = char_to_word[c_start]
        end_w_idx = char_to_word[c_end - 1]
        if w_idx < min_word_index or words[w_idx].rel_start > max_rel_start or words[w_idx].rel_start < -0.25:
            continue
        # Guard against `第一时间` etc. (already excluded by regex unit, double-check next char)
        matched = m.group(0)
        if matched.startswith("第一") and len(matched) == 3 and c_end < len(full_str):
            # e.g. `第一期` inside a sentence vs `第一集`
            if matched[-1] == "期" and pause_before_word(w_idx) < 0.35 and w_idx > 0:
                continue
        # Homophone units `[级计起急几期]` require either pause >= 0.25s or `w_idx >= min_word_index` after intro
        if matched[-1] in "级计起急几期" and w_idx > 0 and pause_before_word(w_idx) < 0.20 and len(matched) < 4:
            continue
        rolled_idx = maybe_rollback_title_prefix(w_idx)
        candidates.append(
            ChapterMarkerHit(
                word_index=rolled_idx,
                marker_word_index=w_idx,
                end_word_index=end_w_idx,
                start=words[rolled_idx].start,
                rel_start=words[rolled_idx].rel_start,
                matched_text=matched,
                kind="numeric",
            )
        )

    # 2. Phonetic-corrupted `第` (`这六百九十二集`, `对四百三十三集`, `他一百五十几`, `也九十九集`)
    for m in CORRUPTED_DI_MARKER_RE.finditer(full_str):
        c_start, c_end = m.start(), m.end()
        w_idx = char_to_word[c_start]
        end_w_idx = char_to_word[c_end - 1]
        if w_idx < min_word_index or words[w_idx].rel_start > max_rel_start or words[w_idx].rel_start < -0.25:
            continue
        matched = m.group(0)
        # Require either a pause before w_idx (>=0.35s) or multi-digit episode numeral (>=3 numeral chars)
        num_part = matched[1:-1]
        if pause_before_word(w_idx) < 0.35 and len(num_part) < 3:
            continue
        # Avoid overlapping an already found explicit marker
        if any(abs(h.marker_word_index - w_idx) <= 1 for h in candidates):
            continue
        rolled_idx = maybe_rollback_title_prefix(w_idx)
        candidates.append(
            ChapterMarkerHit(
                word_index=rolled_idx,
                marker_word_index=w_idx,
                end_word_index=end_w_idx,
                start=words[rolled_idx].start,
                rel_start=words[rolled_idx].rel_start,
                matched_text=matched,
                kind="numeric",
            )
        )

    # 3. Bare Chinese episode number (`一百四十九集`, `一千三百九十九集`, `二百零七集`, `一千五百二十三计`)
    for m in BARE_NUM_MARKER_RE.finditer(full_str):
        c_start, c_end = m.start(), m.end()
        if c_start > 0 and full_str[c_start - 1] in ("第" + "这对并他它也地"):
            continue
        w_idx = char_to_word[c_start]
        end_w_idx = char_to_word[c_end - 1]
        if w_idx < min_word_index or words[w_idx].rel_start > max_rel_start or words[w_idx].rel_start < -0.25:
            continue
        matched = m.group(0)
        # Must start at utterance onset (`w_idx == 0`) or after a clear pause (`>= 0.45s`)
        if w_idx > 0 and pause_before_word(w_idx) < 0.45:
            continue
        # Exclude `十二天王`, `二十四小时`, etc. (already restricted to `[章节集回卷级计起急几]`)
        if matched[-1] in "级计起急几" and not any(x in matched for x in "十百千零"):
            continue
        if any(h.marker_word_index <= w_idx <= h.end_word_index for h in candidates):
            continue
        rolled_idx = maybe_rollback_title_prefix(w_idx)
        candidates.append(
            ChapterMarkerHit(
                word_index=rolled_idx,
                marker_word_index=w_idx,
                end_word_index=end_w_idx,
                start=words[rolled_idx].start,
                rel_start=words[rolled_idx].rel_start,
                matched_text=matched,
                kind="numeric",
            )
        )

    # 4. Special chapter markers (`楔子`, `番外`, `后记`/`后继`, `最终章`/`最终账`, `序章`)
    for kw in SPECIAL_CHAPTER_MARKERS:
        pos = 0
        while True:
            idx = full_str.find(kw, pos)
            if idx < 0:
                break
            pos = idx + 1
            w_idx = char_to_word[idx]
            end_w_idx = char_to_word[idx + len(kw) - 1]
            if w_idx < min_word_index or words[w_idx].rel_start > max_rel_start or words[w_idx].rel_start < -0.25:
                continue
            # Require utterance onset or clear prosodic boundary (>= 0.45s pause before w_idx, or preceded by rolled-back book title)
            rolled_idx = maybe_rollback_title_prefix(w_idx)
            if w_idx > 0 and pause_before_word(w_idx) < 0.45 and rolled_idx == w_idx:
                continue
            # `后继` / `最终账` homophones: only valid at start or after >= 0.65s pause
            if kw in ("后继", "最终账") and w_idx > 0 and pause_before_word(w_idx) < 0.65:
                continue
            if any(abs(h.marker_word_index - w_idx) <= 1 for h in candidates):
                continue
            candidates.append(
                ChapterMarkerHit(
                    word_index=rolled_idx,
                    marker_word_index=w_idx,
                    end_word_index=end_w_idx,
                    start=words[rolled_idx].start,
                    rel_start=words[rolled_idx].rel_start,
                    matched_text=kw,
                    kind="special",
                )
            )

    candidates.sort(key=lambda h: (h.start, h.word_index))
    return candidates
