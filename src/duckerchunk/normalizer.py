"""Stage 0: Header/Footer Normalizer and Character Offset Map."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Sequence

_DIGIT_RE = re.compile(r"\d+")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")

# Mapping for legacy Thai Private Use Area (PUA) glyphs commonly emitted by old government/BOT PDFs
_THAI_PUA_TABLE = str.maketrans(
    {
        "\uF700": "\u0E10",  # ฐ (no base)
        "\uF701": "\u0E34",  # ิ
        "\uF702": "\u0E35",  # ี
        "\uF703": "\u0E36",  # ึ
        "\uF704": "\u0E37",  # ื
        "\uF705": "\u0E48",  # ่
        "\uF706": "\u0E49",  # ้
        "\uF707": "\u0E4A",  # ๊
        "\uF708": "\u0E4B",  # ๋
        "\uF709": "\u0E4C",  # ์
        "\uF70A": "\u0E48",  # ่ (shifted)
        "\uF70B": "\u0E49",  # ้ (shifted)
        "\uF70C": "\u0E4A",  # ๊ (shifted)
        "\uF70D": "\u0E4B",  # ๋ (shifted)
        "\uF70E": "\u0E4C",  # ์ (shifted)
        "\uF70F": "\u0E0D",  # ญ (no base)
        "\uF710": "\u0E31",  # ั
        "\uF711": "\u0E4D",  # ํ
        "\uF712": "\u0E47",  # ็
        "\uF713": "\u0E48",  # ่ (top)
        "\uF714": "\u0E49",  # ้ (top)
        "\uF715": "\u0E4A",  # ๊ (top)
        "\uF716": "\u0E4B",  # ๋ (top)
        "\uF717": "\u0E4C",  # ์ (top)
        "\uF718": "\u0E38",  # ุ
        "\uF719": "\u0E39",  # ู
        "\uF71A": "\u0E3A",  # ฺ
    }
)


def normalize_thai_pua(text: str) -> str:
    """Normalize legacy Thai PUA glyphs (\\uF700-\\uF71A) and decomposed Sara Am (\\u0E4D\\u0E32 -> \\u0E33).

    Intended ONLY for `contextual_text`; never mutate `chunk.text` so raw_text slices stay 100% exact.
    """
    if not text:
        return text
    return text.translate(_THAI_PUA_TABLE).replace("\u0E4D\u0E32", "\u0E33")


@dataclass(frozen=True)
class OffsetSegment:
    """Maps a clean-text slice [clean_start, clean_end) back to [raw_start, raw_end)."""

    clean_start: int
    clean_end: int
    raw_start: int
    raw_end: int


class OffsetMap:
    """Bidirectional-friendly offset mapper supporting Delete, Insert, and Replace."""

    def __init__(self, segments: list[OffsetSegment], raw_len: int, clean_len: int) -> None:
        self.segments = segments
        self.raw_len = raw_len
        self.clean_len = clean_len

    @classmethod
    def identity(cls, length: int) -> OffsetMap:
        if length == 0:
            return cls([], 0, 0)
        return cls([OffsetSegment(0, length, 0, length)], length, length)

    @classmethod
    def from_kept_ranges(cls, kept_raw_ranges: list[tuple[int, int]], raw_len: int) -> OffsetMap:
        """Build an OffsetMap from sorted, non-overlapping kept slices of raw_text."""
        segments: list[OffsetSegment] = []
        clean_cursor = 0
        for r_start, r_end in kept_raw_ranges:
            if r_end <= r_start:
                continue
            seg_len = r_end - r_start
            # Merge contiguous segments
            if segments and segments[-1].raw_end == r_start and segments[-1].clean_end == clean_cursor:
                prev = segments[-1]
                segments[-1] = OffsetSegment(prev.clean_start, clean_cursor + seg_len, prev.raw_start, r_end)
            else:
                segments.append(OffsetSegment(clean_cursor, clean_cursor + seg_len, r_start, r_end))
            clean_cursor += seg_len
        return cls(segments, raw_len, clean_cursor)

    def map_span(self, clean_start: int, clean_end: int) -> tuple[int, int]:
        """Map [clean_start, clean_end) in current text to [raw_start, raw_end) in raw_text."""
        if clean_start >= clean_end or not self.segments:
            return (0, 0)

        raw_start: int | None = None
        raw_end: int | None = None

        for seg in self.segments:
            if seg.clean_end <= clean_start:
                continue
            if seg.clean_start >= clean_end:
                break

            overlap_c_start = max(clean_start, seg.clean_start)
            overlap_c_end = min(clean_end, seg.clean_end)
            c_len = seg.clean_end - seg.clean_start
            r_len = seg.raw_end - seg.raw_start

            if c_len == r_len:
                # 1-to-1 character correspondence
                mapped_r_start = seg.raw_start + (overlap_c_start - seg.clean_start)
                mapped_r_end = seg.raw_start + (overlap_c_end - seg.clean_start)
            else:
                # Insert or Replace block: snap start/end to the enclosing raw span
                mapped_r_start = seg.raw_start
                mapped_r_end = seg.raw_end

            if raw_start is None:
                raw_start = mapped_r_start
            raw_end = mapped_r_end

        if raw_start is None or raw_end is None:
            return (0, 0)
        return (raw_start, raw_end)

    def compose_replacements(
        self,
        replacements: list[tuple[int, int, str]],
        original_clean_text: str,
    ) -> tuple[str, OffsetMap]:
        """Apply sorted non-overlapping (start, end, replacement_str) edits and compose OffsetMap."""
        if not replacements:
            return original_clean_text, self

        new_parts: list[str] = []
        new_segments: list[OffsetSegment] = []
        cursor = 0
        new_cursor = 0

        for edit_start, edit_end, rep_str in replacements:
            if edit_start > cursor:
                unchanged = original_clean_text[cursor:edit_start]
                new_parts.append(unchanged)
                r_s, r_e = self.map_span(cursor, edit_start)
                # Preserve exact 1-to-1 sub-segments if possible
                self._append_mapped_slice(new_segments, cursor, edit_start, new_cursor)
                new_cursor += len(unchanged)

            new_parts.append(rep_str)
            if rep_str:
                r_s, r_e = self.map_span(edit_start, edit_end)
                if edit_start == edit_end:
                    # Pure insert: anchor to surrounding raw position
                    r_pos = self.map_span(max(0, edit_start - 1), min(len(original_clean_text), edit_start + 1))
                    r_s, r_e = r_pos[0], r_pos[0]
                new_segments.append(OffsetSegment(new_cursor, new_cursor + len(rep_str), r_s, r_e))
                new_cursor += len(rep_str)
            cursor = edit_end

        if cursor < len(original_clean_text):
            tail = original_clean_text[cursor:]
            new_parts.append(tail)
            self._append_mapped_slice(new_segments, cursor, len(original_clean_text), new_cursor)
            new_cursor += len(tail)

        return "".join(new_parts), OffsetMap(new_segments, self.raw_len, new_cursor)

    def _append_mapped_slice(
        self,
        target: list[OffsetSegment],
        c_start: int,
        c_end: int,
        new_c_offset: int,
    ) -> None:
        shift = new_c_offset - c_start
        for seg in self.segments:
            if seg.clean_end <= c_start:
                continue
            if seg.clean_start >= c_end:
                break
            ov_start = max(c_start, seg.clean_start)
            ov_end = min(c_end, seg.clean_end)
            c_len = seg.clean_end - seg.clean_start
            r_len = seg.raw_end - seg.raw_start
            if c_len == r_len:
                r_start = seg.raw_start + (ov_start - seg.clean_start)
                r_end = seg.raw_start + (ov_end - seg.clean_start)
            else:
                r_start, r_end = seg.raw_start, seg.raw_end
            target.append(OffsetSegment(ov_start + shift, ov_end + shift, r_start, r_end))


@dataclass(frozen=True)
class NormalizedDocument:
    """Output of Stage 0 Header/Footer Normalizer."""

    raw_text: str
    clean_text: str
    offset_map: OffsetMap
    page_char_ranges: list[tuple[int, int]] | None  # 1-indexed via index + 1
    removed_lines_count: int = 0

    def get_page_range(self, raw_start: int, raw_end: int) -> tuple[int, int] | None:
        """Return 1-indexed (start_page, end_page) for a raw_text span, or None for str input."""
        if self.page_char_ranges is None or raw_start >= raw_end:
            return None
        start_page: int | None = None
        end_page: int | None = None
        for idx, (p_start, p_end) in enumerate(self.page_char_ranges, start=1):
            if p_end <= raw_start:
                continue
            if p_start >= raw_end:
                break
            if start_page is None:
                start_page = idx
            end_page = idx
        if start_page is None or end_page is None:
            return None
        return (start_page, end_page)


def _mask_digits(line: str) -> str:
    return _DIGIT_RE.sub("<NUM>", line.strip())


def _is_protected_markdown_line(line: str) -> bool:
    """Skip table rows/separators and list items during header/footer removal."""
    return bool(_TABLE_LINE_RE.match(line) or _LIST_LINE_RE.match(line))


def normalize_pages(
    input_data: str | Sequence[str],
    *,
    remove_headers_footers: bool = True,
    min_pages_for_removal: int = 3,
    edge_lines: int = 1,
    min_repeat_ratio: float = 0.5,
) -> NormalizedDocument:
    """Run Stage 0 Header/Footer Normalizer with Digit Masking and OffsetMap.

    - For `str` input: skips header/footer removal and sets `page_char_ranges=None`.
    - For `list[str]` input: joins pages with `\\n`, computes 1-indexed page ranges,
      and removes repeated edge headers/footers only when `len(pages) >= min_pages_for_removal`.
    """
    if isinstance(input_data, str):
        return NormalizedDocument(
            raw_text=input_data,
            clean_text=input_data,
            offset_map=OffsetMap.identity(len(input_data)),
            page_char_ranges=None,
            removed_lines_count=0,
        )

    pages = list(input_data)
    if not pages:
        return NormalizedDocument(
            raw_text="",
            clean_text="",
            offset_map=OffsetMap.identity(0),
            page_char_ranges=[],
            removed_lines_count=0,
        )

    joined_raw_text = "\n".join(pages)
    page_char_ranges: list[tuple[int, int]] = []
    cursor = 0
    for idx, page in enumerate(pages):
        p_start = cursor
        p_end = cursor + len(page)
        page_char_ranges.append((p_start, p_end))
        cursor = p_end + (1 if idx < len(pages) - 1 else 0)

    if not remove_headers_footers or len(pages) < min_pages_for_removal:
        return NormalizedDocument(
            raw_text=joined_raw_text,
            clean_text=joined_raw_text,
            offset_map=OffsetMap.identity(len(joined_raw_text)),
            page_char_ranges=page_char_ranges,
            removed_lines_count=0,
        )

    # Collect masked edge lines (top `edge_lines` and bottom `edge_lines` non-empty lines per page)
    top_counter: Counter[str] = Counter()
    bottom_counter: Counter[str] = Counter()
    page_lines_info: list[list[tuple[int, int, str, bool]]] = []  # (raw_s, raw_e, line_text, has_newline)

    raw_cursor = 0
    for p_idx, page in enumerate(pages):
        lines = page.splitlines(keepends=True)
        if not lines and page == "":
            # Empty page
            if p_idx < len(pages) - 1:
                raw_cursor += 1
            page_lines_info.append([])
            continue

        info: list[tuple[int, int, str, bool]] = []
        non_empty_indices: list[int] = []
        for l_idx, raw_line in enumerate(lines):
            l_start = raw_cursor
            l_end = raw_cursor + len(raw_line)
            raw_cursor = l_end
            stripped = raw_line.rstrip("\r\n")
            if stripped.strip():
                non_empty_indices.append(l_idx)
            info.append((l_start, l_end, stripped, raw_line.endswith("\n")))

        # Account for the '\n' page separator between pages
        if p_idx < len(pages) - 1:
            raw_cursor += 1

        page_lines_info.append(info)

        top_candidates = non_empty_indices[:edge_lines]
        bottom_candidates = non_empty_indices[-edge_lines:] if len(non_empty_indices) > edge_lines else []

        seen_top: set[str] = set()
        for idx in top_candidates:
            line_txt = info[idx][2]
            if not _is_protected_markdown_line(line_txt):
                masked = _mask_digits(line_txt)
                if masked not in seen_top:
                    top_counter[masked] += 1
                    seen_top.add(masked)

        seen_bottom: set[str] = set()
        for idx in bottom_candidates:
            line_txt = info[idx][2]
            if not _is_protected_markdown_line(line_txt):
                masked = _mask_digits(line_txt)
                if masked not in seen_bottom:
                    bottom_counter[masked] += 1
                    seen_bottom.add(masked)

    min_count = max(2, math.ceil(len(pages) * min_repeat_ratio))
    repeated_top = {k for k, v in top_counter.items() if v >= min_count}
    repeated_bottom = {k for k, v in bottom_counter.items() if v >= min_count}

    kept_ranges: list[tuple[int, int]] = []
    clean_parts: list[str] = []
    removed_count = 0

    for p_idx, info in enumerate(page_lines_info):
        non_empty_indices = [i for i, item in enumerate(info) if item[2].strip()]
        top_set = set(non_empty_indices[:edge_lines])
        bottom_set = set(non_empty_indices[-edge_lines:]) if len(non_empty_indices) > edge_lines else set()

        for l_idx, (l_start, l_end, line_txt, _) in enumerate(info):
            is_edge = l_idx in top_set or l_idx in bottom_set
            masked = _mask_digits(line_txt) if line_txt.strip() else ""
            should_remove = (
                is_edge
                and not _is_protected_markdown_line(line_txt)
                and (
                    (l_idx in top_set and masked in repeated_top)
                    or (l_idx in bottom_set and masked in repeated_bottom)
                )
            )
            if should_remove:
                removed_count += 1
                continue

            kept_ranges.append((l_start, l_end))
            clean_parts.append(joined_raw_text[l_start:l_end])

        # Keep the '\n' page separator
        if p_idx < len(pages) - 1:
            sep_start = page_char_ranges[p_idx][1]
            sep_end = sep_start + 1
            kept_ranges.append((sep_start, sep_end))
            clean_parts.append("\n")

    clean_text = "".join(clean_parts)
    offset_map = OffsetMap.from_kept_ranges(kept_ranges, len(joined_raw_text))
    return NormalizedDocument(
        raw_text=joined_raw_text,
        clean_text=clean_text,
        offset_map=offset_map,
        page_char_ranges=page_char_ranges,
        removed_lines_count=removed_count,
    )
