"""Stage 3: Smart Chunk Packer, Budget Accounting, and Offline Tokenizer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Callable
import warnings

from duckerchunk.boundary import (
    THAI_COMBINING_MARKS,
    repair_fake_newlines,
    snap_grapheme_boundary,
    split_paragraphs_and_clauses,
)
from duckerchunk.guardrail import BlockType, DetectedBlock
from duckerchunk.normalizer import OffsetMap, normalize_thai_pua

_THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\s\u0E00-\u0E7F]")

_DEFAULT_TOKENIZER_WARNED = False


def _resolve_token_counter(tokenizer: str | Path | Any | None) -> Callable[[str], int]:
    """Resolve an offline-safe token counting function without requiring tiktoken/transformers imports."""
    global _DEFAULT_TOKENIZER_WARNED

    if tokenizer is None or tokenizer == "default":
        if not _DEFAULT_TOKENIZER_WARNED:
            warnings.warn(
                "Using approximate Thai-calibrated heuristic tokenizer ('default'). "
                "Pass a local path to tokenizer.json (e.g. BAAI/bge-m3) for exact token budgets.",
                UserWarning,
                stacklevel=3,
            )
            _DEFAULT_TOKENIZER_WARNED = True
        return TokenCounter._heuristic_count

    if isinstance(tokenizer, (str, Path)):
        path = Path(tokenizer)
        if not path.is_file():
            raise FileNotFoundError(
                f"Tokenizer file not found at '{path}'. "
                "Online model downloading is disabled in offline/air-gapped mode; "
                "provide a valid local path to tokenizer.json or use tokenizer='default'."
            )
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        return lambda txt: len(tok.encode(txt, add_special_tokens=False).ids)

    # Check .encode before callable() because HuggingFace PreTrainedTokenizerBase
    # objects are callable (__call__ returns BatchEncoding, not int).
    if hasattr(tokenizer, "encode"):
        def _duck_encode_count(txt: str) -> int:
            try:
                enc = tokenizer.encode(txt, add_special_tokens=False)
            except TypeError:
                enc = tokenizer.encode(txt)
            if hasattr(enc, "ids"):
                return len(enc.ids)
            return len(enc)

        return _duck_encode_count

    if callable(tokenizer):
        return tokenizer

    raise TypeError(f"Unsupported tokenizer type: {type(tokenizer)!r}")


class TokenCounter:
    """Offline-first token counter supporting heuristic fallback, local JSON, Callables, and Duck-typed objects."""

    def __init__(self, tokenizer: str | Path | Any | None = "default") -> None:
        self._encode_fn = _resolve_token_counter(tokenizer)

    @staticmethod
    def _heuristic_count(text: str) -> int:
        if not text:
            return 0
        thai_count = len(_THAI_CHAR_RE.findall(text))
        non_thai_text = _THAI_CHAR_RE.sub(" ", text)
        non_thai_tokens = len(_WORD_RE.findall(non_thai_text))
        return math.ceil(thai_count / 2.5) + non_thai_tokens

    def count(self, text: str) -> int:
        if not text:
            return 0
        return self._encode_fn(text)


@dataclass(frozen=True)
class PackedChunk:
    """Intermediate chunk produced by Stage 3 before final schema assembly."""

    text: str
    contextual_text: str
    token_count: int
    block_type: BlockType
    heading_path: tuple[str, ...]
    raw_start: int
    raw_end: int
    boundary_type: str = "RULE"


def format_header_prefix(heading_path: tuple[str, ...]) -> str:
    if not heading_path:
        return ""
    return f"[{' > '.join(heading_path)}] "


def _grapheme_safe_split_by_budget(
    text: str,
    max_tokens: int,
    counter: TokenCounter,
    prefix: str = "",
) -> list[tuple[int, int]]:
    """Split an oversized string into (start, end) slices respecting Thai combining marks and max_tokens."""
    if not text:
        return []
    if counter.count(prefix + text) <= max_tokens:
        return [(0, len(text))]

    spans: list[tuple[int, int]] = []
    n = len(text)
    start = 0

    while start < n:
        # Binary search for the largest end in (start, n] that fits max_tokens
        lo = start + 1
        hi = n
        best = start + 1
        while lo <= hi:
            mid = (lo + hi) // 2
            snap = snap_grapheme_boundary(text, mid, min_idx=start)
            if snap <= start:
                snap = min(n, start + 1)
            candidate = prefix + text[start:snap]
            if counter.count(candidate) <= max_tokens:
                best = snap
                lo = mid + 1
            else:
                hi = mid - 1

        best = snap_grapheme_boundary(text, best, min_idx=start)
        if best <= start:
            best = min(n, start + 1)

        spans.append((start, best))
        start = best

    return spans


def _fit_heading_path(
    heading_path: tuple[str, ...],
    block_prefix: str,
    chunk_size: int,
    min_content_tokens: int,
    counter: TokenCounter,
) -> tuple[tuple[str, ...], int]:
    """Truncate heading_path from top-most level until content_budget >= min_content_tokens (or empty)."""
    current = heading_path
    while True:
        hdr_str = format_header_prefix(current)
        used = counter.count(hdr_str + block_prefix)
        if chunk_size - used >= min_content_tokens or not current:
            return current, chunk_size - used
        current = current[1:]


def pack_blocks(
    blocks: list[DetectedBlock],
    clean_text: str,
    raw_text: str,
    stage0_offset_map: OffsetMap,
    *,
    chunk_size: int,
    chunk_overlap: int,
    max_overlap_tokens: int,
    inject_headers: bool,
    counter: TokenCounter,
) -> list[PackedChunk]:
    """Stage 3: Pack and split detected blocks under Hard Invariant `token_count <= chunk_size`."""
    min_content_tokens = max(64, int(chunk_size * 0.25))
    chunks: list[PackedChunk] = []

    for blk in blocks:
        base_headings = blk.heading_path if inject_headers else ()

        if blk.block_type == "table":
            chunks.extend(
                _pack_table_block(
                    blk,
                    clean_text,
                    raw_text,
                    stage0_offset_map,
                    base_headings=base_headings,
                    chunk_size=chunk_size,
                    min_content_tokens=min_content_tokens,
                    counter=counter,
                )
            )
        elif blk.block_type == "list":
            chunks.extend(
                _pack_list_block(
                    blk,
                    clean_text,
                    raw_text,
                    stage0_offset_map,
                    base_headings=base_headings,
                    chunk_size=chunk_size,
                    min_content_tokens=min_content_tokens,
                    counter=counter,
                )
            )
        else:
            chunks.extend(
                _pack_prose_block(
                    blk,
                    clean_text,
                    raw_text,
                    stage0_offset_map,
                    base_headings=base_headings,
                    chunk_size=chunk_size,
                    min_content_tokens=min_content_tokens,
                    chunk_overlap=chunk_overlap,
                    max_overlap_tokens=max_overlap_tokens,
                    counter=counter,
                )
            )

    return chunks


def _pack_table_block(
    blk: DetectedBlock,
    clean_text: str,
    raw_text: str,
    offset_map: OffsetMap,
    *,
    base_headings: tuple[str, ...],
    chunk_size: int,
    min_content_tokens: int,
    counter: TokenCounter,
) -> list[PackedChunk]:
    assert blk.table_header_span is not None
    hdr_s, hdr_e = blk.table_header_span
    table_header_str = clean_text[hdr_s:hdr_e] + "\n"

    fitted_headings, content_budget = _fit_heading_path(
        base_headings, table_header_str, chunk_size, min_content_tokens, counter
    )

    # Fallback: table header too wide even after truncating heading_path -> downgrade to prose by Row Boundary
    if content_budget < min_content_tokens:
        warnings.warn(
            "Markdown table header exceeds available chunk_size budget; "
            "downgrading table block to prose split by row boundary ('\\n').",
            UserWarning,
            stacklevel=2,
        )
        all_rows = [blk.table_header_span, *blk.row_spans]
        downgrade_headings, prose_budget = _fit_heading_path(
            base_headings, "", chunk_size, min_content_tokens, counter
        )
        hdr_prefix = format_header_prefix(downgrade_headings)
        return _pack_row_spans(
            all_rows,
            clean_text,
            raw_text,
            offset_map,
            block_type="prose",
            headings=downgrade_headings,
            prefix=hdr_prefix,
            chunk_size=chunk_size,
            counter=counter,
        )

    if not blk.row_spans:
        raw_s, raw_e = offset_map.map_span(hdr_s, hdr_e)
        hdr_prefix = format_header_prefix(fitted_headings)
        ctx = hdr_prefix + clean_text[hdr_s:hdr_e]
        return [
            PackedChunk(
                text=raw_text[raw_s:raw_e],
                contextual_text=ctx,
                token_count=counter.count(ctx),
                block_type="table",
                heading_path=fitted_headings,
                raw_start=raw_s,
                raw_end=raw_e,
            )
        ]

    full_prefix = format_header_prefix(fitted_headings) + table_header_str
    return _pack_row_spans(
        list(blk.row_spans),
        clean_text,
        raw_text,
        offset_map,
        block_type="table",
        headings=fitted_headings,
        prefix=full_prefix,
        chunk_size=chunk_size,
        counter=counter,
    )


def _pack_row_spans(
    spans: list[tuple[int, int]],
    clean_text: str,
    raw_text: str,
    offset_map: OffsetMap,
    *,
    block_type: BlockType,
    headings: tuple[str, ...],
    prefix: str,
    chunk_size: int,
    counter: TokenCounter,
) -> list[PackedChunk]:
    out: list[PackedChunk] = []
    cur_group: list[tuple[int, int]] = []

    def flush_group() -> None:
        if not cur_group:
            return
        c_s = cur_group[0][0]
        c_e = cur_group[-1][1]
        body = "\n".join(clean_text[s:e] for s, e in cur_group)
        ctx = normalize_thai_pua(prefix + body)
        raw_s, raw_e = offset_map.map_span(c_s, c_e)
        out.append(
            PackedChunk(
                text=raw_text[raw_s:raw_e],
                contextual_text=ctx,
                token_count=counter.count(ctx),
                block_type=block_type,
                heading_path=headings,
                raw_start=raw_s,
                raw_end=raw_e,
            )
        )

    for s, e in spans:
        row_txt = clean_text[s:e]
        if not cur_group:
            if counter.count(prefix + row_txt) <= chunk_size:
                cur_group.append((s, e))
            else:
                # FM-12: single row exceeds content_budget -> split inside row under chunk_size
                for sub_s, sub_e in _grapheme_safe_split_by_budget(row_txt, chunk_size, counter, prefix=prefix):
                    abs_s, abs_e = s + sub_s, s + sub_e
                    ctx = normalize_thai_pua(prefix + clean_text[abs_s:abs_e])
                    raw_s, raw_e = offset_map.map_span(abs_s, abs_e)
                    out.append(
                        PackedChunk(
                            text=raw_text[raw_s:raw_e],
                            contextual_text=ctx,
                            token_count=counter.count(ctx),
                            block_type=block_type,
                            heading_path=headings,
                            raw_start=raw_s,
                            raw_end=raw_e,
                        )
                    )
            continue

        candidate_body = "\n".join(clean_text[gs:ge] for gs, ge in [*cur_group, (s, e)])
        if counter.count(prefix + candidate_body) <= chunk_size:
            cur_group.append((s, e))
        else:
            flush_group()
            cur_group = []
            if counter.count(prefix + row_txt) <= chunk_size:
                cur_group.append((s, e))
            else:
                for sub_s, sub_e in _grapheme_safe_split_by_budget(row_txt, chunk_size, counter, prefix=prefix):
                    abs_s, abs_e = s + sub_s, s + sub_e
                    ctx = normalize_thai_pua(prefix + clean_text[abs_s:abs_e])
                    raw_s, raw_e = offset_map.map_span(abs_s, abs_e)
                    out.append(
                        PackedChunk(
                            text=raw_text[raw_s:raw_e],
                            contextual_text=ctx,
                            token_count=counter.count(ctx),
                            block_type=block_type,
                            heading_path=headings,
                            raw_start=raw_s,
                            raw_end=raw_e,
                        )
                    )

    flush_group()
    return out


def _pack_list_block(
    blk: DetectedBlock,
    clean_text: str,
    raw_text: str,
    offset_map: OffsetMap,
    *,
    base_headings: tuple[str, ...],
    chunk_size: int,
    min_content_tokens: int,
    counter: TokenCounter,
) -> list[PackedChunk]:
    stem_str = (clean_text[blk.list_stem_span[0]:blk.list_stem_span[1]] + "\n") if blk.list_stem_span else ""
    fitted_headings, content_budget = _fit_heading_path(
        base_headings, stem_str, chunk_size, min_content_tokens, counter
    )

    if stem_str and content_budget < min_content_tokens:
        warnings.warn(
            "List stem exceeds available chunk_size budget; omitting list stem from contextual_text.",
            UserWarning,
            stacklevel=2,
        )
        stem_str = ""
        fitted_headings, content_budget = _fit_heading_path(
            base_headings, "", chunk_size, min_content_tokens, counter
        )

    prefix = format_header_prefix(fitted_headings) + stem_str
    out: list[PackedChunk] = []
    cur_items: list[tuple[int, int, str]] = []  # (clean_s, clean_e, repaired_item_text)

    def flush_items() -> None:
        if not cur_items:
            return
        c_s = cur_items[0][0]
        c_e = cur_items[-1][1]
        body = "\n".join(txt for _, _, txt in cur_items)
        ctx = normalize_thai_pua(prefix + body)
        raw_s, raw_e = offset_map.map_span(c_s, c_e)
        out.append(
            PackedChunk(
                text=raw_text[raw_s:raw_e],
                contextual_text=ctx,
                token_count=counter.count(ctx),
                block_type="list",
                heading_path=fitted_headings,
                raw_start=raw_s,
                raw_end=raw_e,
            )
        )

    for item_s, item_e in blk.item_spans:
        raw_item = clean_text[item_s:item_e]
        repaired_item = repair_fake_newlines(raw_item)
        item_txt = repaired_item.text

        if not cur_items:
            if counter.count(prefix + item_txt) <= chunk_size:
                cur_items.append((item_s, item_e, item_txt))
            else:
                # FM-12: single list item exceeds content_budget
                for sub_s, sub_e in _grapheme_safe_split_by_budget(item_txt, chunk_size, counter, prefix=prefix):
                    c_sub_s, c_sub_e = repaired_item.offset_map.map_span(sub_s, sub_e)
                    abs_s, abs_e = item_s + c_sub_s, item_s + c_sub_e
                    ctx = normalize_thai_pua(prefix + item_txt[sub_s:sub_e])
                    raw_s, raw_e = offset_map.map_span(abs_s, abs_e)
                    out.append(
                        PackedChunk(
                            text=raw_text[raw_s:raw_e],
                            contextual_text=ctx,
                            token_count=counter.count(ctx),
                            block_type="list",
                            heading_path=fitted_headings,
                            raw_start=raw_s,
                            raw_end=raw_e,
                        )
                    )
            continue

        cand_body = "\n".join([*(t for _, _, t in cur_items), item_txt])
        if counter.count(prefix + cand_body) <= chunk_size:
            cur_items.append((item_s, item_e, item_txt))
        else:
            flush_items()
            cur_items = []
            if counter.count(prefix + item_txt) <= chunk_size:
                cur_items.append((item_s, item_e, item_txt))
            else:
                for sub_s, sub_e in _grapheme_safe_split_by_budget(item_txt, chunk_size, counter, prefix=prefix):
                    c_sub_s, c_sub_e = repaired_item.offset_map.map_span(sub_s, sub_e)
                    abs_s, abs_e = item_s + c_sub_s, item_s + c_sub_e
                    ctx = normalize_thai_pua(prefix + item_txt[sub_s:sub_e])
                    raw_s, raw_e = offset_map.map_span(abs_s, abs_e)
                    out.append(
                        PackedChunk(
                            text=raw_text[raw_s:raw_e],
                            contextual_text=ctx,
                            token_count=counter.count(ctx),
                            block_type="list",
                            heading_path=fitted_headings,
                            raw_start=raw_s,
                            raw_end=raw_e,
                        )
                    )

    flush_items()
    return out


def _pack_prose_block(
    blk: DetectedBlock,
    clean_text: str,
    raw_text: str,
    offset_map: OffsetMap,
    *,
    base_headings: tuple[str, ...],
    chunk_size: int,
    min_content_tokens: int,
    chunk_overlap: int,
    max_overlap_tokens: int,
    counter: TokenCounter,
) -> list[PackedChunk]:
    fitted_headings, _ = _fit_heading_path(base_headings, "", chunk_size, min_content_tokens, counter)
    prefix = format_header_prefix(fitted_headings)

    block_clean = clean_text[blk.clean_start:blk.clean_end]
    repaired = repair_fake_newlines(block_clean)
    para_clause_spans = split_paragraphs_and_clauses(repaired.text)

    # Build paragraph-grouped atomic clauses: list[list[(clean_s, clean_e, rep_s, rep_e)]]
    paragraphs: list[list[tuple[int, int, int, int]]] = []
    for p_spans in para_clause_spans:
        p_clauses: list[tuple[int, int, int, int]] = []
        for cs, ce in p_spans:
            c_txt = repaired.text[cs:ce]
            if not c_txt.strip():
                continue
            if counter.count(prefix + c_txt) <= chunk_size:
                mapped_s, mapped_e = repaired.offset_map.map_span(cs, ce)
                p_clauses.append((blk.clean_start + mapped_s, blk.clean_start + mapped_e, cs, ce))
            else:
                # FM-01: Long clause exceeding budget -> grapheme-safe split
                for sub_s, sub_e in _grapheme_safe_split_by_budget(c_txt, chunk_size, counter, prefix=prefix):
                    abs_r_s, abs_r_e = cs + sub_s, cs + sub_e
                    mapped_s, mapped_e = repaired.offset_map.map_span(abs_r_s, abs_r_e)
                    p_clauses.append((blk.clean_start + mapped_s, blk.clean_start + mapped_e, abs_r_s, abs_r_e))
        if p_clauses:
            paragraphs.append(p_clauses)

    if not paragraphs:
        return []

    out: list[PackedChunk] = []
    cur: list[tuple[int, int, int, int]] = []
    prev_chunk_clauses: list[tuple[int, int, int, int]] = []

    def flush_current() -> None:
        nonlocal cur, prev_chunk_clauses
        if not cur:
            return
        c_s = cur[0][0]
        c_e = cur[-1][1]
        ctx = normalize_thai_pua(prefix + repaired.text[cur[0][2]:cur[-1][3]])
        raw_s, raw_e = offset_map.map_span(c_s, c_e)
        out.append(
            PackedChunk(
                text=raw_text[raw_s:raw_e],
                contextual_text=ctx,
                token_count=counter.count(ctx),
                block_type="prose",
                heading_path=fitted_headings,
                raw_start=raw_s,
                raw_end=raw_e,
            )
        )
        prev_chunk_clauses = cur
        cur = []

    def _apply_overlap_for_next(next_first_rs: int, next_end_re: int) -> None:
        """Apply bounded overlap only if it does not force splitting a paragraph that fits whole."""
        if chunk_overlap <= 0 or not prev_chunk_clauses or max_overlap_tokens <= 0:
            return
        overlap_candidates = prev_chunk_clauses[-chunk_overlap:]
        while overlap_candidates:
            ov_body = repaired.text[overlap_candidates[0][2]:overlap_candidates[-1][3]]
            cand_with_next = repaired.text[overlap_candidates[0][2]:next_end_re]
            if (
                counter.count(ov_body) <= max_overlap_tokens
                and counter.count(prefix + cand_with_next) <= chunk_size
            ):
                cur.extend(overlap_candidates)
                return
            overlap_candidates = overlap_candidates[1:]

    for para in paragraphs:
        para_txt = repaired.text[para[0][2]:para[-1][3]]
        para_fits_alone = counter.count(prefix + para_txt) <= chunk_size

        # Case 1: Whole paragraph fits into current chunk
        if cur:
            cand_whole = repaired.text[cur[0][2]:para[-1][3]]
            if counter.count(prefix + cand_whole) <= chunk_size:
                cur.extend(para)
                continue

            # Case 2: Flush current chunk at paragraph boundary if next paragraph fits whole on its own
            if para_fits_alone:
                flush_current()
                _apply_overlap_for_next(para[0][2], para[-1][3])
                cur.extend(para)
                continue
        else:
            if para_fits_alone:
                _apply_overlap_for_next(para[0][2], para[-1][3])
                cur.extend(para)
                continue

        # Case 3: Single paragraph exceeds effective_budget -> pack clause-by-clause
        if cur:
            # Flush before oversized paragraph to avoid mixing tail of previous paragraph unless empty
            flush_current()

        idx = 0
        while idx < len(para):
            if not cur:
                _apply_overlap_for_next(para[idx][2], para[idx][3])
            while idx < len(para):
                first_rs = cur[0][2] if cur else para[idx][2]
                cand_body = repaired.text[first_rs:para[idx][3]]
                if counter.count(prefix + cand_body) <= chunk_size:
                    cur.append(para[idx])
                    idx += 1
                else:
                    break
            if not cur:
                cur.append(para[idx])
                idx += 1
            elif idx < len(para) and len(cur) > 1:
                last_txt = repaired.text[cur[-1][2]:cur[-1][3]].strip()
                next_txt = repaired.text[para[idx][2]:para[idx][3]].lstrip()
                if next_txt.startswith("มาตรา"):
                    if last_txt.startswith("พระราชบัญญัติ") or last_txt.startswith("พระราชกำหนด"):
                        cur.pop()
                        idx -= 1
                    elif (
                        len(cur) >= 2
                        and last_txt.isdigit()
                        and len(last_txt) == 4
                        and repaired.text[cur[-2][2]:cur[-2][3]].strip().endswith("พ.ศ.")
                    ):
                        cur.pop()
                        idx -= 1
                        prev_txt = repaired.text[cur[-1][2]:cur[-1][3]].strip()
                        if len(cur) > 1 and (
                            prev_txt.startswith("พระราชบัญญัติ") or prev_txt.startswith("พระราชกำหนด")
                        ):
                            cur.pop()
                            idx -= 1
            if idx < len(para):
                flush_current()

    flush_current()
    return out
