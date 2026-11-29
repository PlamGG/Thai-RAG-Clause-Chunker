"""Stage 2A: Fake Newline Repair and Thread-Safe Rule-Based Boundary Splitter."""

from __future__ import annotations

from dataclasses import dataclass
import re
import threading
from typing import Callable

from duckerchunk.normalizer import OffsetMap, OffsetSegment

THAI_COMBINING_MARKS = frozenset(
    "\u0E31\u0E34\u0E35\u0E36\u0E37\u0E38\u0E39\u0E3A"
    "\u0E47\u0E48\u0E49\u0E4A\u0E4B\u0E4C\u0E4D\u0E4E"
)
_THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")
_WORD_NUM_CHAR_RE = re.compile(r"[0-9A-Za-z]")
_COMBINING_AFTER_NL_RE = re.compile(r"(?:\r?\n)+(?=[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E])")
_SINGLE_NL_RE = re.compile(r"(?<!\n)\r?\n(?!\n)")
_CONNECTIVE_BOUNDARY_RE = re.compile(
    r"(?<=\S)\s+(?=(?:หาก|เว้นแต่|ทั้งนี้|อย่างไรก็ตาม|ดังนั้น|กล่าวคือ|อนึ่ง|นอกจากนี้|ในกรณีที่|เมื่อ|มาตรา\s+\d+|ข้อ\s+\d+))"
)
_LEGAL_HEAD_HINT_RE = re.compile(
    r"(?<!ตาม\s)(?<!แห่ง\s)(?<!ใน\s)(?<!ของ\s)(?<!เว้นแต่\s)(?<!ภายใต้บังคับ\s)"
    r"(?<!หรือ\s)(?<!และ\s)(?<!กับ\s)(?<!บังคับ\s)(?<!แก้ไข\s)"
    r"(?:พระราชบัญญัติ|พระราชกำหนด|หมวด\s+\d+|มาตรา\s+\d+)"
)
_FALLBACK_SPLIT_RE = re.compile(r"(?:\n{2,}|(?<=[.!?])\s+)")

_thread_local = threading.local()


@dataclass(frozen=True)
class RepairedSpan:
    """Repaired text with OffsetMap back to the input slice."""

    text: str
    offset_map: OffsetMap


def snap_grapheme_boundary(text: str, split_idx: int, min_idx: int = 0) -> int:
    """Snap a split boundary so the right-hand slice never starts with a Thai combining mark
    and never splits contiguous ASCII digits or Latin letters mid-word/mid-number.

    Moves backward across contiguous combining marks plus 1 base consonant (or across
    contiguous ASCII word/number characters) while staying strictly > `min_idx`.
    If moving backward would cross `<= min_idx`, moves forward past combining marks instead.
    """
    n = len(text)
    if split_idx <= min_idx or split_idx >= n:
        return split_idx

    # 1. Thai combining marks: walk backward across marks + 1 base consonant
    if text[split_idx] in THAI_COMBINING_MARKS:
        idx = split_idx
        while idx > min_idx and text[idx] in THAI_COMBINING_MARKS:
            idx -= 1
        if idx > min_idx and text[idx] not in THAI_COMBINING_MARKS:
            return idx

        fwd = split_idx
        while fwd < n and text[fwd] in THAI_COMBINING_MARKS:
            fwd += 1
        return fwd if fwd < n else split_idx

    # 2. Contiguous ASCII digits or Latin letters: walk backward to start of number/word
    if _WORD_NUM_CHAR_RE.match(text[split_idx]) and _WORD_NUM_CHAR_RE.match(text[split_idx - 1]):
        idx = split_idx
        while idx > min_idx and _WORD_NUM_CHAR_RE.match(text[idx - 1]):
            idx -= 1
        if idx > min_idx:
            return idx

    return split_idx


def _is_kv_or_repeated_prefix_line(line_a: str, line_b: str) -> bool:
    """Detect bullet-less list / key-value short lines that should NOT be concatenated without space."""
    a = line_a.strip()
    b = line_b.strip()
    if not a or not b or len(a) > 80 or len(b) > 80:
        return False
    if ":" in a and ":" in b:
        return True
    # Check repeated prefix >= 3 chars (e.g. "ประเภท..." / "ประเภท...")
    if len(a) >= 3 and len(b) >= 3 and a[:4] == b[:4]:
        return True
    return False


def repair_fake_newlines(text: str) -> RepairedSpan:
    """Repair fake newlines inside prose or list continuation lines.

    Policy:
    - If one or more newlines appear directly before a Thai combining mark (e.g. ต\\n๊ะ, ค\\n\\nุณ),
      join with "" unconditionally to restore the split syllable.
    - Preserve double newlines (\\n\\n) as paragraph breaks otherwise.
    - Digit + \\n + Digit joins with "" (e.g. พ.ศ. 25\\n60 -> 2560).
    - Bullet-less list / Key-Value short lines join with " " instead of "".
    - If both sides of a single \\n are Thai characters, delete the newline (join without space).
    - Otherwise, replace the newline with a single space (or delete if space already exists).
    """
    if not text or "\n" not in text:
        return RepairedSpan(text=text, offset_map=OffsetMap.identity(len(text)))

    replacements: list[tuple[int, int, str]] = []
    occupied_spans: list[tuple[int, int]] = []

    # 1. Repair any newline(s) directly preceding a Thai combining mark
    for m in _COMBINING_AFTER_NL_RE.finditer(text):
        s, e = m.span()
        replacements.append((s, e, ""))
        occupied_spans.append((s, e))

    # 2. Repair standard single newlines
    for m in _SINGLE_NL_RE.finditer(text):
        s, e = m.span()
        if any(os <= s and e <= oe for os, oe in occupied_spans):
            continue
        prev_ch = text[s - 1] if s > 0 else ""
        next_ch = text[e] if e < len(text) else ""

        line_a_start = text.rfind("\n", 0, s) + 1
        line_b_end = text.find("\n", e)
        if line_b_end == -1:
            line_b_end = len(text)
        line_a = text[line_a_start:s]
        line_b = text[e:line_b_end]

        if prev_ch in (" ", "\t") or next_ch in (" ", "\t"):
            rep = ""
        elif prev_ch.isdigit() and next_ch.isdigit():
            rep = ""
        elif _is_kv_or_repeated_prefix_line(line_a, line_b):
            rep = " "
        elif _THAI_CHAR_RE.match(prev_ch) and _THAI_CHAR_RE.match(next_ch):
            rep = ""
        else:
            rep = " "
        replacements.append((s, e, rep))

    if not replacements:
        return RepairedSpan(text=text, offset_map=OffsetMap.identity(len(text)))

    replacements.sort(key=lambda x: x[0])
    identity = OffsetMap.identity(len(text))
    repaired_text, offset_map = identity.compose_replacements(replacements, text)
    return RepairedSpan(text=repaired_text, offset_map=offset_map)


def _get_crfcut_tokenizer() -> Callable[[str], list[str]] | None:
    """Return a thread-local crfcut sentence tokenizer, or None if unavailable."""
    if hasattr(_thread_local, "tokenizer"):
        return _thread_local.tokenizer

    try:
        from pythainlp.tokenize import sent_tokenize

        # Warm up on this thread to verify python-crfsuite works offline
        sent_tokenize("ทดสอบระบบตัดประโยค", engine="crfcut")

        def _tokenize(txt: str) -> list[str]:
            return sent_tokenize(txt, engine="crfcut")

        _thread_local.tokenizer = _tokenize
    except Exception:
        _thread_local.tokenizer = None

    return _thread_local.tokenizer


def _pure_python_clause_split(text: str) -> list[str]:
    """Pure-Python fallback splitter using paragraph breaks, punctuation, and Thai connectives."""
    parts: list[str] = []
    for para in _FALLBACK_SPLIT_RE.split(text):
        if not para:
            continue
        sub_parts = _CONNECTIVE_BOUNDARY_RE.split(para)
        for sp in sub_parts:
            if sp:
                parts.append(sp)
    return parts if parts else ([text] if text else [])


def split_clauses_with_spans(text: str) -> list[tuple[int, int]]:
    """Split repaired prose text into (start, end) clause spans preserving exact slices."""
    if not text:
        return []

    tokenizer = _get_crfcut_tokenizer()
    if tokenizer is not None:
        raw_pieces = tokenizer(text)
        # Further refine overly long single pieces at Thai connective boundaries
        pieces: list[str] = []
        for p in raw_pieces:
            if len(p) > 200:
                pieces.extend(_CONNECTIVE_BOUNDARY_RE.split(p))
            else:
                pieces.append(p)
    else:
        pieces = _pure_python_clause_split(text)

    spans: list[tuple[int, int]] = []
    cursor = 0
    for piece in pieces:
        if not piece:
            continue
        idx = text.find(piece, cursor)
        if idx == -1:
            # Fallback if tokenizer altered whitespace slightly
            stripped = piece.strip()
            idx = text.find(stripped, cursor) if stripped else -1
            if idx == -1:
                continue
            end_idx = idx + len(stripped)
        else:
            end_idx = idx + len(piece)

        if idx > cursor:
            # Attach leading whitespace to the span or skip pure-whitespace gap
            gap = text[cursor:idx]
            if gap.strip():
                spans.append((cursor, idx))
        spans.append((idx, end_idx))
        cursor = end_idx

    if cursor < len(text) and text[cursor:].strip():
        spans.append((cursor, len(text)))

    if not spans:
        return [(0, len(text))] if text.strip() else []

    # Apply Thai Legal Soft Boundary Hint before standalone legal headers (e.g. พระราชบัญญัติ / มาตรา X)
    hinted_spans: list[tuple[int, int]] = []
    for s, e in spans:
        sub = text[s:e]
        last_cut = 0
        for m in _LEGAL_HEAD_HINT_RE.finditer(sub):
            pos = m.start()
            if pos > last_cut and (
                sub[pos - 1].isspace()
                or (m.group(0).startswith("พระราช") and _THAI_CHAR_RE.match(sub[pos - 1]))
            ):
                hinted_spans.append((s + last_cut, s + pos))
                last_cut = pos
        if last_cut < len(sub):
            hinted_spans.append((s + last_cut, e))

    # Snap every internal boundary so no clause starts with a Thai combining mark or mid-number/word
    snapped: list[tuple[int, int]] = []
    for s, e in hinted_spans:
        min_s = snapped[-1][0] if snapped else 0
        adj_s = snap_grapheme_boundary(text, s, min_idx=min_s) if s > 0 else 0
        adj_e = snap_grapheme_boundary(text, e, min_idx=adj_s) if e < len(text) else len(text)
        if adj_e > adj_s:
            if snapped and adj_s < snapped[-1][1]:
                prev_s, _ = snapped[-1]
                snapped[-1] = (prev_s, adj_s)
                if snapped[-1][1] <= snapped[-1][0]:
                    snapped.pop()
            snapped.append((adj_s, adj_e))

    return [sp for sp in snapped if sp[1] > sp[0] and text[sp[0]:sp[1]].strip()]


def split_paragraphs_and_clauses(text: str) -> list[list[tuple[int, int]]]:
    """Split repaired prose text into paragraph groups, each containing (start, end) clause spans."""
    if not text or not text.strip():
        return []

    para_groups: list[list[tuple[int, int]]] = []
    para_starts = [0]
    for m in re.finditer(r"\n{2,}", text):
        para_starts.append(m.end())

    boundaries = [*para_starts, len(text)]
    # Pair consecutive paragraph starts, trimming trailing \n{2,}
    idx = 0
    for m in re.finditer(r"\n{2,}", text):
        p_s = idx
        p_e = m.start()
        if p_e > p_s and text[p_s:p_e].strip():
            sub_spans = split_clauses_with_spans(text[p_s:p_e])
            para_groups.append([(p_s + cs, p_s + ce) for cs, ce in sub_spans])
        idx = m.end()

    if idx < len(text) and text[idx:].strip():
        sub_spans = split_clauses_with_spans(text[idx:])
        para_groups.append([(idx + cs, idx + ce) for cs, ce in sub_spans])

    return para_groups
