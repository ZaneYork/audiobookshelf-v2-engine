"""Data-only Executable Anchor Rule DSL (v2) — Zero eval/arbitrary-regex execution.

Supports:
- `syllables`: whitespace-separated pinyin syllable slots (plus automatic Hanzi -> syllable
  expansion for hybrid rules like `欢迎收听 * da wei du shu ren >> 收听精彩内容`),
  `|` same-slot OR, `||` full-rule alternatives, `>>` start-to-end span operator,
  `*` bounded 0..max_gap syllable gap (default 12, max 32, plus digit-run capture on trailing `*`),
  and scaled edit tolerance (>=5 slots: 1 edit, >=8 slots: 2 edits).
- `han-pattern`: Chinese literals, `(听|片)` single-char OR groups, `{{number}}`, `*`, `||`, `>>`.
- `pinyin` & `text`: full-phrase or `>>` approximate DP sequence matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .text_norm import (
    DIGITS_ZH,
    WordSpan,
    char_syllables,
    normalize_syllable,
    plain_chars,
    simplify,
    text_to_syllables,
)

MODES = ("syllables", "han-pattern", "pinyin", "text")
DEFAULT_GAP = 16
STUDIO_SPAN_GAP = 52
MAX_GAP = 64

DIGIT_SYLLABLES: Set[str] = {
    "ling", "yi", "yao", "er", "liang", "san", "si", "wu", "liu", "qi", "ba", "jiu", "shi",
}


def rule_hash(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SlotAtom:
    gap: bool = False
    trailing_gap: bool = False
    number_run: bool = False
    choices: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SubPattern:
    slots: Tuple[SlotAtom, ...]
    literal_count: int


@dataclass(frozen=True)
class CompiledVariant:
    """Either a single pattern `[p0]` or a `start >> end` span `[p0, p1]`."""
    parts: Tuple[SubPattern, ...]
    raw: str


@dataclass(frozen=True)
class CompiledRule:
    id: str
    album_id: str
    name: str
    kind: str  # 'intro' | 'outro'
    mode: str  # 'syllables' | 'han-pattern' | 'pinyin' | 'text'
    expression: str
    max_gap: int = DEFAULT_GAP
    variants: Tuple[CompiledVariant, ...] = ()
    allow_m4b_drift: bool = False
    is_partial_drift_suffix: bool = False
    priority: int = 0


@dataclass(frozen=True)
class AnchorHit:
    rule_id: str
    kind: str
    mode: str
    first_word: int
    last_word: int
    start: float       # Source-time start
    end: float         # Source-time end
    rel_start: float   # Chapter-relative start
    rel_end: float     # Chapter-relative end
    score: float
    edits: int
    gap_tokens: int
    matched_slots: int
    text: str
    variant_raw: str = ""


def syllable_close(a: str, b: str) -> bool:
    """Check if two pinyin syllables are phonetically close (<=1 char edit or nasal/retroflex pair)."""
    if a == b:
        return True
    # Common Mandarin front/back nasal & retroflex confusions in ASR
    if {a + "g", b + "g"} and (a + "g" == b or b + "g" == a):
        return True
    for p1, p2 in (("zh", "z"), ("ch", "c"), ("sh", "s"), ("l", "n"), ("f", "h"), ("r", "l")):
        if (a.startswith(p1) and b == p2 + a[len(p1):]) or (b.startswith(p1) and a == p2 + b[len(p1):]):
            return True
    if abs(len(a) - len(b)) > 1:
        return False
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
            continue
        edits += 1
        if edits > 1:
            return False
        if len(a) > len(b):
            i += 1
        elif len(a) < len(b):
            j += 1
        else:
            i += 1
            j += 1
    return edits + (len(a) - i) + (len(b) - j) <= 1


def _compile_syllable_subpattern(expr: str) -> SubPattern:
    raw_tokens = expr.strip().split()
    if not raw_tokens:
        raise ValueError("Empty syllable subpattern")
    atoms: List[SlotAtom] = []
    for tok in raw_tokens:
        if tok == "*":
            if atoms and atoms[-1].gap:
                continue
            atoms.append(SlotAtom(gap=True))
            continue
        if tok == "{{number}}":
            atoms.append(SlotAtom(number_run=True))
            continue
        if "|" in tok:
            choices_set: List[str] = []
            for alt in tok.split("|"):
                alt = alt.strip()
                if not alt:
                    raise ValueError(f"Empty choice in slot {tok!r}")
                # Support single Hanzi inside `|` (e.g. 听|片) or pinyin syllable
                if re.fullmatch(r"[A-Za-züǖǘǚǜv:1-5]+", alt):
                    ns = normalize_syllable(alt)
                    if not ns or len(ns) > 12:
                        raise ValueError(f"Invalid syllable {alt!r}")
                    if ns not in choices_set:
                        choices_set.append(ns)
                else:
                    syls = text_to_syllables(alt)
                    if len(syls) != 1:
                        raise ValueError(f"Multi-syllable choice {alt!r} not allowed inside single slot OR")
                    for hs in char_syllables(alt) or syls:
                        if hs not in choices_set:
                            choices_set.append(hs)
            atoms.append(SlotAtom(choices=tuple(choices_set)))
        elif re.fullmatch(r"[A-Za-züǖǘǚǜv:1-5]+", tok):
            ns = normalize_syllable(tok)
            if not ns:
                raise ValueError(f"Invalid syllable token {tok!r}")
            atoms.append(SlotAtom(choices=(ns,)))
        else:
            # Hybrid Hanzi/digits inside syllables expression: expand contextualized syllables
            i = 0
            s_norm = simplify(tok)
            while i < len(s_norm):
                if s_norm.startswith("{{number}}", i):
                    atoms.append(SlotAtom(number_run=True))
                    i += len("{{number}}")
                    continue
                ch = s_norm[i]
                if ch == "*":
                    if not (atoms and atoms[-1].gap):
                        atoms.append(SlotAtom(gap=True))
                    i += 1
                    continue
                if ch == "(":
                    end = s_norm.find(")", i + 1)
                    if end < 0:
                        raise ValueError(f"Unclosed group in {tok!r}")
                    group_choices: List[str] = []
                    for g_alt in s_norm[i + 1 : end].split("|"):
                        for gs in char_syllables(g_alt) or text_to_syllables(g_alt):
                            if gs not in group_choices:
                                group_choices.append(gs)
                    if not group_choices:
                        raise ValueError(f"Empty group in {tok!r}")
                    atoms.append(SlotAtom(choices=tuple(group_choices)))
                    i = end + 1
                    continue
                # Consume contiguous Hanzi run for contextualized pypinyin + heteronym union
                m_han = re.match(r"[\u3400-\u4dbf\u4e00-\u9fff〇\d]+", s_norm[i:])
                if m_han:
                    run = m_han.group(0)
                    ctx_syls = text_to_syllables(run)
                    run_clean = plain_chars(run, digits_to_zh=True)
                    if len(ctx_syls) == len(run_clean):
                        for idx_c, ch_c in enumerate(run_clean):
                            c_opts = [ctx_syls[idx_c]]
                            for h_opt in char_syllables(ch_c):
                                if h_opt not in c_opts:
                                    c_opts.append(h_opt)
                            atoms.append(SlotAtom(choices=tuple(c_opts)))
                    else:
                        for cs in ctx_syls:
                            atoms.append(SlotAtom(choices=(cs,)))
                    i += len(run)
                    continue
                m_asc = re.match(r"[a-z]+", s_norm[i:])
                if m_asc:
                    atoms.append(SlotAtom(choices=(m_asc.group(0),)))
                    i += len(m_asc.group(0))
                    continue
                i += 1

    # Convert leading gap (forbidden except ignore) and mark trailing `*` as `trailing_gap`
    while atoms and atoms[0].gap:
        atoms.pop(0)
    if atoms and atoms[-1].gap:
        atoms[-1] = SlotAtom(gap=False, trailing_gap=True)

    literals = sum(1 for a in atoms if not a.gap and not a.trailing_gap and not a.number_run)
    if literals < 2:
        raise ValueError(f"Anchor subpattern {expr!r} needs at least 2 literal slots (got {literals})")
    if sum(1 for a in atoms if a.gap) > 4:
        raise ValueError(f"Too many bounded gaps in {expr!r}")
    return SubPattern(slots=tuple(atoms), literal_count=literals)


def _compile_han_subpattern(expr: str) -> SubPattern:
    s = simplify(expr.strip())
    atoms: List[SlotAtom] = []
    i = 0
    while i < len(s):
        if s.startswith("{{number}}", i):
            atoms.append(SlotAtom(number_run=True))
            i += len("{{number}}")
            continue
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c == "*":
            if not (atoms and atoms[-1].gap):
                atoms.append(SlotAtom(gap=True))
            i += 1
            continue
        if c == "(":
            end = s.find(")", i + 1)
            if end < 0:
                raise ValueError(f"Unclosed group in {expr!r}")
            alts = [plain_chars(x) for x in s[i + 1 : end].split("|")]
            if len(alts) < 2 or any(len(x) != 1 for x in alts):
                raise ValueError(f"Han group must contain >=2 single-char literals: {expr!r}")
            uniq: List[str] = []
            for x in alts:
                if x not in uniq:
                    uniq.append(x)
            atoms.append(SlotAtom(choices=tuple(uniq)))
            i = end + 1
            continue
        if c in ")|[]{}?^$\\+<>":
            raise ValueError(f"Unsupported regex metacharacter {c!r} in han-pattern {expr!r}")
        for pc in plain_chars(c, digits_to_zh=True):
            atoms.append(SlotAtom(choices=(pc,)))
        i += 1

    while atoms and atoms[0].gap:
        atoms.pop(0)
    if atoms and atoms[-1].gap:
        atoms[-1] = SlotAtom(gap=False, trailing_gap=True)

    literals = sum(1 for a in atoms if not a.gap and not a.trailing_gap and not a.number_run)
    if literals < 2:
        raise ValueError(f"Han subpattern {expr!r} needs >=2 literal chars")
    return SubPattern(slots=tuple(atoms), literal_count=literals)


def compile_rule(
    expression: str,
    kind: str,
    mode: str = "syllables",
    album_id: str = "default",
    name: str = "",
    rule_id: Optional[str] = None,
    max_gap: Optional[int] = None,
    allow_m4b_drift: bool = False,
    is_partial_drift_suffix: bool = False,
    priority: int = 0,
) -> CompiledRule:
    """Compile a declarative anchor rule into a safe, bounded executable structure."""
    if kind not in ("intro", "outro"):
        raise ValueError(f"Invalid rule kind: {kind!r}")
    if mode not in MODES:
        raise ValueError(f"Invalid rule mode: {mode!r}")
    if max_gap is not None and (not isinstance(max_gap, int) or not (0 <= max_gap <= MAX_GAP)):
        raise ValueError(f"max_gap must be int in 0..{MAX_GAP}")
    if not isinstance(expression, str) or not (1 <= len(expression) <= 2048):
        raise ValueError("Invalid expression length")

    raw_variants = [v.strip() for v in expression.split("||") if v.strip()]
    if not raw_variants or len(raw_variants) > 12:
        raise ValueError("Expression must contain 1..12 `||` alternatives")

    compiled_variants: List[CompiledVariant] = []
    max_literals = 0
    for rv in raw_variants:
        parts_raw = [p.strip() for p in rv.split(">>")]
        if len(parts_raw) > 2 or any(not p for p in parts_raw):
            raise ValueError(f"Invalid `>>` span in {rv!r}")
        sub_parts: List[SubPattern] = []
        for pr in parts_raw:
            if mode in ("syllables", "pinyin"):
                sp = _compile_syllable_subpattern(pr)
            else:
                sp = _compile_han_subpattern(pr)
            max_literals = max(max_literals, sp.literal_count)
            sub_parts.append(sp)
        compiled_variants.append(CompiledVariant(parts=tuple(sub_parts), raw=rv))

    if max_gap is None:
        max_gap = STUDIO_SPAN_GAP if max_literals >= 7 else DEFAULT_GAP

    norm_expr = " || ".join(v.raw for v in compiled_variants)
    rid = rule_id or ("rule-" + rule_hash([album_id, kind, mode, norm_expr, max_gap])[:20])
    return CompiledRule(
        id=rid,
        album_id=album_id,
        name=name or f"{kind}-{mode}",
        kind=kind,
        mode=mode,
        expression=norm_expr,
        max_gap=max_gap,
        variants=tuple(compiled_variants),
        allow_m4b_drift=allow_m4b_drift,
        is_partial_drift_suffix=is_partial_drift_suffix,
        priority=priority,
    )


@dataclass
class TokenStream:
    tokens: List[Tuple[str, ...]]  # Each token slot holds (primary, ...heteronyms)
    word_map: List[int]            # Maps token index -> index in `words`
    words: Sequence[WordSpan]


def build_token_stream(words: Sequence[WordSpan], mode: str) -> TokenStream:
    tokens: List[Tuple[str, ...]] = []
    word_map: List[int] = []
    use_syl = mode in ("syllables", "pinyin")
    for w_idx, w in enumerate(words):
        s_norm = simplify(w.text)
        for m in re.finditer(r"[\u3400-\u4dbf\u4e00-\u9fff〇]+|[0-9]+|[a-z]+", s_norm):
            chunk = m.group(0)
            if use_syl:
                if chunk[0].isdigit():
                    for d in chunk:
                        zh_d = DIGITS_ZH[int(d)]
                        opts = tuple(char_syllables(zh_d) or text_to_syllables(zh_d))
                        if opts:
                            tokens.append(opts)
                            word_map.append(w_idx)
                elif "a" <= chunk[0] <= "z":
                    # Handle English credit token `audio` (either single word `audio` or split `au` `d` `io` or `奥迪欧`)
                    if chunk == "audio":
                        # Represent `audio` so it matches both `audio` AND `ao di o`? Keep `audio` as 1 token
                        tokens.append(("audio", "ao"))
                        word_map.append(w_idx)
                    else:
                        tokens.append((chunk,))
                        word_map.append(w_idx)
                else:
                    ctx = text_to_syllables(chunk)
                    clean_c = plain_chars(chunk, digits_to_zh=True)
                    if len(ctx) == len(clean_c):
                        for ci, ch in enumerate(clean_c):
                            opts_list = [ctx[ci]]
                            for ho in char_syllables(ch):
                                if ho not in opts_list:
                                    opts_list.append(ho)
                            tokens.append(tuple(opts_list))
                            word_map.append(w_idx)
                    else:
                        for cs in ctx:
                            tokens.append((cs,))
                            word_map.append(w_idx)
            else:
                for pc in plain_chars(chunk, digits_to_zh=True):
                    tokens.append((pc,))
                    word_map.append(w_idx)
    return TokenStream(tokens=tokens, word_map=word_map, words=words)


def _allowed_edits(literal_count: int, mode: str) -> int:
    if mode == "text":
        return 1 if literal_count >= 8 else 0
    if mode == "han-pattern":
        return 1 if literal_count >= 7 else 0
    # `syllables` and `pinyin`: brief specifies >=5 slots: 1 edit, >=8 slots: 2 edits
    if literal_count < 5:
        return 0
    if literal_count < 8:
        return 1
    if literal_count < 16:
        return 2
    return 3


def _consume_trailing_digits(stream: TokenStream, pos: int) -> int:
    """Greedily advance across contiguous spoken digits (e.g. QQ group numbers) before a pause."""
    n = len(stream.tokens)
    cur = pos
    non_digit_budget = 2  # Tolerate up to 2 ASR homophones inside a 9-digit QQ number (e.g. `是` for `四`)
    consumed = 0
    while cur < n and consumed < 14:
        w_cur = stream.words[stream.word_map[cur]]
        if cur > pos:
            w_prev = stream.words[stream.word_map[cur - 1]]
            # Stop immediately at any prosodic pause >= 0.50s
            if w_cur.start - w_prev.end >= 0.50:
                break
        tok_opts = stream.tokens[cur]
        is_dig = any(t in DIGIT_SYLLABLES or t in set(DIGITS_ZH + "幺两") for t in tok_opts)
        if is_dig:
            cur += 1
            consumed += 1
        elif consumed >= 2 and non_digit_budget > 0 and cur + 1 < n:
            # Check if next token returns to digits without a pause
            w_next = stream.words[stream.word_map[cur + 1]]
            next_is_dig = any(t in DIGIT_SYLLABLES or t in set(DIGITS_ZH + "幺两") for t in stream.tokens[cur + 1])
            if next_is_dig and (w_next.start - w_cur.end < 0.35):
                non_digit_budget -= 1
                cur += 1
                consumed += 1
            else:
                break
        else:
            break
    return cur if consumed >= 3 else pos


def _match_subpattern(
    sub: SubPattern,
    stream: TokenStream,
    mode: str,
    max_gap: int,
    min_token_pos: int = 0,
) -> List[Tuple[int, int, float, int, int]]:
    """Return list of `(tok_start, tok_end, score, edits, gaps)` matches."""
    n_tok = len(stream.tokens)
    if n_tok == 0 or n_tok > 2400:
        return []

    allow_edit = _allowed_edits(sub.literal_count, mode)
    slots = sub.slots
    m_slots = len(slots)
    raw_hits: List[Tuple[int, int, float, int, int]] = []

    for begin in range(min_token_pos, n_tok):
        # Quick pre-filter on slot 0 to keep search super fast:
        # Either slot 0 matches (exact or close) at `begin`, OR (when allow_edit >= 1) slot 1 matches at `begin`/`begin+1`.
        first_atom = slots[0]
        if first_atom.choices:
            tok0 = stream.tokens[begin]
            exact0 = any(c in tok0 for c in first_atom.choices)
            if not exact0:
                if allow_edit == 0:
                    continue
                close0 = mode in ("syllables", "pinyin") and any(
                    syllable_close(c, t) for c in first_atom.choices for t in tok0
                )
                if not close0:
                    # Allow 1st-slot substitution/deletion ONLY if slot 1 matches cleanly right here or at begin+1
                    if m_slots < 2 or not slots[1].choices:
                        continue
                    s1_ok = any(
                        begin + d < n_tok and any(c in stream.tokens[begin + d] for c in slots[1].choices)
                        for d in (0, 1)
                    )
                    if not s1_ok:
                        continue

        # Bounded DFS/BFS state: (at_slot, pos, edits_float_x2, gaps)
        # Note: close phonetic substitution costs 1 edit (x2 = 2), arbitrary substitution/deletion/insertion costs 1 edit (x2 = 2, tie-broken slightly worse)
        stack: List[Tuple[int, int, int, int, float]] = [(0, begin, 0, 0, 0.0)]
        best_seen: Dict[Tuple[int, int], Tuple[int, int]] = {}
        work = 0
        while stack and work < 8000:
            work += 1
            at, pos, edits, gaps, penalty = stack.pop()
            state_key = (at, pos)
            prev_best = best_seen.get(state_key)
            if prev_best is not None and prev_best[0] <= edits and prev_best[1] <= gaps:
                continue
            best_seen[state_key] = (edits, gaps)

            if at == m_slots:
                if pos > begin:
                    score = max(0.0, 1.0 - (edits + penalty) / max(1, sub.literal_count))
                    raw_hits.append((begin, pos, score, edits, gaps))
                continue

            atom = slots[at]
            if atom.gap:
                # Push larger gaps first so smaller gaps are popped first
                upper = min(max_gap, n_tok - pos)
                for g in range(upper, -1, -1):
                    stack.append((at + 1, pos + g, edits, gaps + g, penalty))
                continue

            if atom.trailing_gap:
                end_pos = _consume_trailing_digits(stream, pos)
                stack.append((at + 1, end_pos, edits, gaps + (end_pos - pos), penalty))
                continue

            if atom.number_run:
                end_pos = _consume_trailing_digits(stream, pos)
                if end_pos > pos:
                    stack.append((at + 1, end_pos, edits, gaps, penalty))
                continue

            if pos < n_tok:
                tok_opts = stream.tokens[pos]
                exact = any(c in tok_opts for c in atom.choices)
                if exact:
                    stack.append((at + 1, pos + 1, edits, gaps, penalty))
                elif edits < allow_edit:
                    is_close = mode in ("syllables", "pinyin") and any(
                        syllable_close(c, t) for c in atom.choices for t in tok_opts
                    )
                    if is_close:
                        stack.append((at + 1, pos + 1, edits + 1, gaps, penalty))
                    elif at > 0 or sub.literal_count >= 6:
                        # General 1-slot ASR substitution (slightly higher tie-break penalty 0.15)
                        stack.append((at + 1, pos + 1, edits + 1, gaps, penalty + 0.15))

            # Deletion / insertion inside the anchor when edit budget allows
            if edits < allow_edit and at > 0:
                stack.append((at + 1, pos, edits + 1, gaps, penalty + 0.10))
                if pos < n_tok:
                    stack.append((at, pos + 1, edits + 1, gaps, penalty + 0.10))

    # Deduplicate by word span `(first_word, last_word)`, keeping highest score & fewest gaps
    by_word_span: Dict[Tuple[int, int], Tuple[int, int, float, int, int]] = {}
    raw_hits.sort(key=lambda h: (-h[2], h[3], h[4], -(h[1] - h[0]), h[0]))
    for h in raw_hits:
        fw = stream.word_map[h[0]]
        lw = stream.word_map[h[1] - 1]
        key = (fw, lw)
        if key not in by_word_span:
            by_word_span[key] = h
    return list(by_word_span.values())


def find_rule_occurrences(
    rule: CompiledRule,
    words: Sequence[WordSpan],
    max_span_seconds: float = 48.0,
) -> List[AnchorHit]:
    """Find all occurrences of a compiled rule on a normalized `WordSpan` sequence."""
    if not words:
        return []
    stream = build_token_stream(words, rule.mode)
    if not stream.tokens:
        return []

    hits: List[AnchorHit] = []
    for variant in rule.variants:
        if len(variant.parts) == 1:
            sub = variant.parts[0]
            for tok_s, tok_e, score, edits, gaps in _match_subpattern(
                sub, stream, rule.mode, rule.max_gap
            ):
                fw = stream.word_map[tok_s]
                lw = stream.word_map[tok_e - 1]
                w_start = words[fw]
                w_end = words[lw]
                if w_end.end - w_start.start > max_span_seconds:
                    continue
                hits.append(
                    AnchorHit(
                        rule_id=rule.id,
                        kind=rule.kind,
                        mode=rule.mode,
                        first_word=fw,
                        last_word=lw,
                        start=w_start.start,
                        end=w_end.end,
                        rel_start=w_start.rel_start,
                        rel_end=w_end.rel_end,
                        score=round(score, 4),
                        edits=edits,
                        gap_tokens=gaps,
                        matched_slots=sub.literal_count,
                        text="".join(w.text for w in words[fw : lw + 1]),
                        variant_raw=variant.raw,
                    )
                )
        else:
            left_sub, right_sub = variant.parts
            left_matches = _match_subpattern(left_sub, stream, rule.mode, rule.max_gap)
            if not left_matches:
                continue
            right_matches = _match_subpattern(right_sub, stream, rule.mode, rule.max_gap)
            for ls, le, lscore, ledits, lgaps in left_matches:
                l_fw = stream.word_map[ls]
                for rs, re_pos, rscore, redits, rgaps in right_matches:
                    if rs < le:
                        continue
                    r_lw = stream.word_map[re_pos - 1]
                    dur = words[r_lw].end - words[l_fw].start
                    if dur <= 0.3 or dur > max_span_seconds or (rs - le) > 220:
                        continue
                    comb_score = min(lscore, rscore)
                    hits.append(
                        AnchorHit(
                            rule_id=rule.id,
                            kind=rule.kind,
                            mode=rule.mode,
                            first_word=l_fw,
                            last_word=r_lw,
                            start=words[l_fw].start,
                            end=words[r_lw].end,
                            rel_start=words[l_fw].rel_start,
                            rel_end=words[r_lw].rel_end,
                            score=round(comb_score, 4),
                            edits=ledits + redits,
                            gap_tokens=lgaps + rgaps + (rs - le),
                            matched_slots=left_sub.literal_count + right_sub.literal_count,
                            text="".join(w.text for w in words[l_fw : r_lw + 1]),
                            variant_raw=variant.raw,
                        )
                    )

    # Deduplicate by `(first_word, last_word)` keeping best score & longest matched_slots
    hits.sort(key=lambda h: (-h.score, -h.matched_slots, h.edits, h.gap_tokens, h.first_word))
    uniq: Dict[Tuple[int, int], AnchorHit] = {}
    for h in hits:
        k = (h.first_word, h.last_word)
        if k not in uniq:
            uniq[k] = h
    return list(uniq.values())
