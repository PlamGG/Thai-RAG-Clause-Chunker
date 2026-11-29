"""Stage 1: Rule Guardrail / Block Detection (Zero-ML, < 1 ms on CPU)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Literal

from duckerchunk.boundary import THAI_COMBINING_MARKS

BlockType = Literal["prose", "table", "list"]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_THAI_HEADING_RE = re.compile(
    r"^(?:(หมวด(?:ที่)?\s*\d+[^\n]*)|(ส่วนที่\s*\d+[^\n]*)|(ข้อ\s*\d+(?:\.\d+)*\.?\s+[^\n]{2,60}))$"
)
_THAI_SECTION_PEEK_RE = re.compile(r"^(มาตรา\s*\d+(?:/\d+)?)\b")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")
_LIST_ITEM_RE = re.compile(r"^(\s*)(?:([-*+])|(\d+[.)]))\s+(.*)$")


@dataclass(frozen=True)
class DetectedBlock:
    """Structural block detected in clean_text (offsets are in clean_text)."""

    block_type: BlockType
    clean_start: int
    clean_end: int
    heading_path: tuple[str, ...]
    # For table: (header_start, header_end) covers header + separator
    table_header_span: tuple[int, int] | None = None
    row_spans: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    # For list: optional stem span and per-item spans (including continuation lines)
    list_stem_span: tuple[int, int] | None = None
    item_spans: tuple[tuple[int, int], ...] = field(default_factory=tuple)


def _line_spans(text: str) -> list[tuple[int, int, str]]:
    """Return [(start, end_without_newline, line_text), ...] for each line."""
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.rstrip("\r\n")
        spans.append((cursor, cursor + len(stripped), stripped))
        cursor += len(raw_line)
    return spans


def detect_blocks(clean_text: str) -> list[DetectedBlock]:
    """Detect headings, markdown tables, giant lists (with continuation lines), and prose blocks.

    Does NOT split by token budget; Stage 3 handles all budget splitting.
    """
    if not clean_text or not clean_text.strip():
        return []

    lines = _line_spans(clean_text)
    n = len(lines)
    heading_stack: list[tuple[int, str]] = []
    blocks: list[DetectedBlock] = []

    def current_headings() -> tuple[str, ...]:
        return tuple(title for _, title in heading_stack)

    prose_start: int | None = None
    prose_end: int | None = None
    in_code_block = False
    fence_prefix = ""

    def flush_prose() -> None:
        nonlocal prose_start, prose_end
        if prose_start is not None and prose_end is not None and prose_end > prose_start:
            if clean_text[prose_start:prose_end].strip():
                blocks.append(
                    DetectedBlock(
                        block_type="prose",
                        clean_start=prose_start,
                        clean_end=prose_end,
                        heading_path=current_headings(),
                    )
                )
        prose_start = None
        prose_end = None

    i = 0
    while i < n:
        l_start, l_end, l_text = lines[i]
        stripped = l_text.strip()

        # 0. FM-14: Fenced Code Block Guard (``` or ~~~)
        if stripped.startswith("```") or stripped.startswith("~~~"):
            cur_fence = stripped[:3]
            if not in_code_block:
                in_code_block = True
                fence_prefix = cur_fence
            elif cur_fence == fence_prefix:
                in_code_block = False
                fence_prefix = ""
            if prose_start is None:
                prose_start = l_start
            prose_end = l_end
            i += 1
            continue

        if in_code_block:
            if prose_start is None:
                prose_start = l_start
            prose_end = l_end
            i += 1
            continue

        # 1. Blank line: preserve paragraph break inside prose, flush list/table handled below
        if not stripped:
            i += 1
            continue

        # 2. Markdown Heading (#, ##, ###, ...) or Standalone Thai Heading (หมวด / ส่วนที่ / ข้อ)
        h_match = _HEADING_RE.match(l_text)
        th_match = _THAI_HEADING_RE.match(stripped) if not h_match and len(stripped) <= 80 else None
        if h_match or th_match:
            flush_prose()
            if h_match:
                level = len(h_match.group(1))
                title = h_match.group(2).strip()
            else:
                assert th_match is not None
                if th_match.group(1):
                    level, title = 2, th_match.group(1).strip()
                elif th_match.group(2):
                    level, title = 3, th_match.group(2).strip()
                else:
                    level, title = 4, th_match.group(3).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            # If the next line starts with a Thai combining mark, a wrapped heading was split mid-syllable
            if i + 1 < n and lines[i + 1][2].strip() and lines[i + 1][2].lstrip()[0] in THAI_COMBINING_MARKS:
                title = title + lines[i + 1][2].strip()
                heading_stack.append((level, title))
                i += 2
                continue
            heading_stack.append((level, title))
            i += 1
            continue

        # 2b. Thai Legal Section Peek ("มาตรา X ...") updates heading_path without stripping the line from prose
        sec_peek = _THAI_SECTION_PEEK_RE.match(stripped)
        if sec_peek:
            flush_prose()
            sec_title = sec_peek.group(1).strip()
            while heading_stack and heading_stack[-1][0] >= 4:
                heading_stack.pop()
            heading_stack.append((4, sec_title))

        # 3. Markdown Table (header row followed by separator row)
        if (
            i + 1 < n
            and _TABLE_ROW_RE.match(l_text)
            and _TABLE_SEP_RE.match(lines[i + 1][2])
        ):
            flush_prose()
            hdr_start = l_start
            hdr_end = lines[i + 1][1]
            row_spans: list[tuple[int, int]] = []
            j = i + 2
            while j < n and _TABLE_ROW_RE.match(lines[j][2]):
                row_spans.append((lines[j][0], lines[j][1]))
                j += 1

            blk_end = row_spans[-1][1] if row_spans else hdr_end
            blocks.append(
                DetectedBlock(
                    block_type="table",
                    clean_start=hdr_start,
                    clean_end=blk_end,
                    heading_path=current_headings(),
                    table_header_span=(hdr_start, hdr_end),
                    row_spans=tuple(row_spans),
                )
            )
            i = j
            continue

        # 4. List Block (supports nested items and continuation lines)
        if _LIST_ITEM_RE.match(l_text):
            # Check if the immediately preceding prose block ends with a list stem (e.g. ending with ':')
            stem_span: tuple[int, int] | None = None
            if prose_start is not None and prose_end is not None:
                prose_slice = clean_text[prose_start:prose_end].rstrip()
                if prose_slice.endswith(":") or prose_slice.endswith("：") or prose_slice.endswith("ดังนี้"):
                    # Split out the last line of prose as stem if multi-line, or whole prose if single-line
                    last_nl = clean_text.rfind("\n", prose_start, prose_end)
                    if last_nl != -1:
                        stem_s = last_nl + 1
                        stem_e = prose_end
                        prose_end = last_nl
                        flush_prose()
                        stem_span = (stem_s, stem_e)
                    else:
                        stem_span = (prose_start, prose_end)
                        prose_start = None
                        prose_end = None
                else:
                    flush_prose()
            else:
                flush_prose()

            item_spans: list[tuple[int, int]] = []
            cur_item_start = l_start
            cur_item_end = l_end
            j = i + 1

            while j < n:
                nl_s, nl_e, nl_txt = lines[j]
                if not nl_txt.strip():
                    break
                if _HEADING_RE.match(nl_txt):
                    break
                if j + 1 < n and _TABLE_ROW_RE.match(nl_txt) and _TABLE_SEP_RE.match(lines[j + 1][2]):
                    break

                m_item = _LIST_ITEM_RE.match(nl_txt)
                if m_item:
                    indent = len(m_item.group(1))
                    # Nested item (indented >= 2 spaces) stays attached to parent item if parent is top-level
                    if indent >= 2 and item_spans or (indent >= 2 and cur_item_start == l_start):
                        # Keep nested item inside current top-level item if top-level indent < indent
                        top_m = _LIST_ITEM_RE.match(lines[i][2])
                        top_indent = len(top_m.group(1)) if top_m else 0
                        if indent > top_indent:
                            cur_item_end = nl_e
                            j += 1
                            continue
                    item_spans.append((cur_item_start, cur_item_end))
                    cur_item_start = nl_s
                    cur_item_end = nl_e
                else:
                    # Continuation line of current list item
                    cur_item_end = nl_e
                j += 1

            item_spans.append((cur_item_start, cur_item_end))
            blk_start = stem_span[0] if stem_span is not None else item_spans[0][0]
            blk_end = item_spans[-1][1]
            blocks.append(
                DetectedBlock(
                    block_type="list",
                    clean_start=blk_start,
                    clean_end=blk_end,
                    heading_path=current_headings(),
                    list_stem_span=stem_span,
                    item_spans=tuple(item_spans),
                )
            )
            i = j
            continue

        # 5. Plain Prose line
        if prose_start is None:
            prose_start = l_start
        prose_end = l_end
        i += 1

    flush_prose()
    return blocks
