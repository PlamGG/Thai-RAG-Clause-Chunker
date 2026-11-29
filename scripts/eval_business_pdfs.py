"""Business Impact Set Evaluation on real PDFs (data/business_pdfs/).

Pipeline: PDF -> PyMuPDF4LLM (page_chunks=True -> list[str]) -> duckerchunk -> Gate G1 Inspection.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Any

import pymupdf4llm
from sentence_transformers import SentenceTransformer

from duckerchunk import ClauseChunker
from duckerchunk.boundary import THAI_COMBINING_MARKS
from duckerchunk.normalizer import normalize_pages


_PUA_OR_SPLIT_AM_RE = re.compile(r"[\uF700-\uF71A]|\u0E4D\u0E32")
_MISSED_PAGE_NUM_RE = re.compile(
    r"^(?:\*\*|__)?(?:(?:หน้า|page|p\.)\s*\d+(?:\s*(?:/|of|จาก)\s*\d+)?|\d{1,4})(?:\*\*|__)?$",
    re.IGNORECASE,
)


def inspect_pdf(pdf_path: Path, chunker: ClauseChunker) -> dict[str, Any]:
    page_dicts = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    pages = [str(p.get("text") or "") for p in page_dicts]
    joined_raw = "\n".join(pages)

    # Normalizer inspection
    norm_doc = normalize_pages(pages, remove_headers_footers=True)
    raw_lines = joined_raw.splitlines()
    clean_lines_set = set(norm_doc.clean_text.splitlines())
    distinct_removed: list[str] = []
    seen_removed: set[str] = set()
    for ln in raw_lines:
        s = ln.strip()
        if s and ln not in clean_lines_set and s not in seen_removed:
            seen_removed.add(s)
            distinct_removed.append(s)

    rng = random.Random(42)
    removed_samples = (
        rng.sample(distinct_removed, min(10, len(distinct_removed)))
        if distinct_removed
        else []
    )

    chunks = chunker.chunk(pages)
    total_chunks = len(chunks)
    cit_ok = sum(1 for c in chunks if joined_raw[c.start_char : c.end_char] == c.text)
    inv_ok = sum(1 for c in chunks if c.token_count <= chunker.chunk_size)
    empty_hdr = sum(1 for c in chunks if not c.heading_path)

    table_chunks = [c for c in chunks if c.block_type == "table"]
    table_intact = sum(
        1 for c in table_chunks if "|" in c.contextual_text and "---" in c.contextual_text
    )
    list_chunks = [c for c in chunks if c.block_type == "list"]
    _list_item_start_re = re.compile(r"^(?:\[.*?\]\s*)?(?:[-*+]|\d+[.)])\s+")
    list_intact = sum(
        1
        for c in list_chunks
        if _list_item_start_re.match(c.contextual_text.strip())
        or ":" in c.contextual_text.splitlines()[0]
        or "ดังนี้" in c.contextual_text.splitlines()[0]
        or re.search(r"(?:^|\n)\s*(?:[-*+]|\d+[.)])\s+", c.contextual_text)
    )

    # Missed-Header Audit: inspect top/bottom 2 non-empty lines of each chunk
    # (excluding tables/lists/code) for standalone page numbers or repeated edge headers.
    edge_line_counts: dict[str, int] = {}
    chunk_edges: list[str] = []
    for c in chunks:
        if c.block_type in ("table", "list", "code"):
            continue
        lines = [ln.strip() for ln in c.text.splitlines() if ln.strip()]
        edges = lines[:2] + (lines[-2:] if len(lines) > 2 else [])
        for ln in edges:
            chunk_edges.append(ln)
            edge_line_counts[ln] = edge_line_counts.get(ln, 0) + 1

    missed_header_lines = 0
    missed_header_samples: list[str] = []
    for ln in chunk_edges:
        is_page_num = bool(_MISSED_PAGE_NUM_RE.match(ln))
        is_repeated_edge = edge_line_counts.get(ln, 0) >= 3 and len(ln) <= 120 and not ln.startswith("#")
        if is_page_num or is_repeated_edge:
            missed_header_lines += 1
            if ln not in missed_header_samples and len(missed_header_samples) < 5:
                missed_header_samples.append(ln)

    # Thai PUA & split Sara Am Normalization Audit
    pua_in_raw_chunks = sum(len(_PUA_OR_SPLIT_AM_RE.findall(c.text)) for c in chunks)
    pua_in_ctx_chunks = sum(len(_PUA_OR_SPLIT_AM_RE.findall(c.contextual_text)) for c in chunks)
    pua_fixed = max(0, pua_in_raw_chunks - pua_in_ctx_chunks)

    grapheme_ok = 0
    for c in chunks:
        s = c.text.lstrip()
        if s and c.start_char > 0 and joined_raw[c.start_char - 1] not in ("\n", " ", "\t"):
            if s[0] in THAI_COMBINING_MARKS:
                continue
        grapheme_ok += 1

    return {
        "file": pdf_path.name,
        "pages": len(pages),
        "raw_chars": len(joined_raw),
        "total_chunks": total_chunks,
        "citation_exactness_pct": round(100.0 * cit_ok / max(1, total_chunks), 2),
        "hard_invariant_pct": round(100.0 * inv_ok / max(1, total_chunks), 2),
        "grapheme_safety_pct": round(100.0 * grapheme_ok / max(1, total_chunks), 2),
        "table_chunks": len(table_chunks),
        "table_intact": f"{table_intact}/{len(table_chunks)}",
        "list_chunks": len(list_chunks),
        "list_intact": f"{list_intact}/{len(list_chunks)}",
        "list_intact_pct": round(100.0 * list_intact / max(1, len(list_chunks)), 2),
        "empty_heading_pct": round(100.0 * empty_hdr / max(1, total_chunks), 2),
        "removed_header_footer_lines": norm_doc.removed_lines_count,
        "removed_line_samples": removed_samples,
        "missed_header_lines": missed_header_lines,
        "missed_header_samples": missed_header_samples,
        "pua_in_raw_chunks": pua_in_raw_chunks,
        "pua_remaining_in_ctx": pua_in_ctx_chunks,
        "pua_fixed": pua_fixed,
    }


def main() -> None:
    pdf_dir = Path("data/business_pdfs")
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found in data/business_pdfs/")
        return

    st = SentenceTransformer("intfloat/multilingual-e5-small")
    chunker = ClauseChunker(chunk_size=384, chunk_overlap=1, tokenizer=st.tokenizer)

    reports = []
    for p in pdf_files:
        print(f"Inspecting {p.name}...", flush=True)
        reports.append(inspect_pdf(p, chunker))

    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
