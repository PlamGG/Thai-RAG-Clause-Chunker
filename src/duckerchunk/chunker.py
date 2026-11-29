"""Main ClauseChunker orchestrator and Chunk output schema."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from duckerchunk.guardrail import detect_blocks
from duckerchunk.normalizer import normalize_pages
from duckerchunk.packer import TokenCounter, pack_blocks


@dataclass(frozen=True)
class Chunk:
    """Output chunk schema preserving exact raw_text slice and contextual embedding text."""

    chunk_id: int
    text: str
    contextual_text: str
    token_count: int
    block_type: str
    heading_path: list[str]
    page_range: tuple[int, int] | None
    start_char: int
    end_char: int
    boundary_type: str = "RULE"


class ClauseChunker:
    """Zero-ML Thai RAG Chunker (v0.1): Stage 0 -> Stage 1 -> Stage 2A -> Stage 3."""

    def __init__(
        self,
        chunk_size: int = 384,
        chunk_overlap: int = 1,
        max_overlap_tokens: int | None = None,
        inject_headers: bool = True,
        tokenizer: str | Path | Any | None = "default",
        profile: str = "rule",
        remove_headers_footers: bool = True,
        max_input_chars: int = 5_000_000,
    ) -> None:
        if chunk_size < 128:
            raise ValueError(f"chunk_size must be >= 128 (got {chunk_size}).")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be >= 0 (got {chunk_overlap}).")
        if profile == "onnx-int8":
            raise NotImplementedError(
                "profile='onnx-int8' is reserved for v0.2 Neural Plug-in (see docs/RFC-v0.2-neural.md). "
                "Use profile='rule' in v0.1."
            )
        if profile != "rule":
            raise ValueError(f"Unsupported profile: {profile!r}. Expected 'rule'.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_overlap_tokens = (
            max_overlap_tokens if max_overlap_tokens is not None else int(chunk_size * 0.25)
        )
        self.inject_headers = inject_headers
        self.profile = profile
        self.remove_headers_footers = remove_headers_footers
        self.max_input_chars = max_input_chars
        self._counter = TokenCounter(tokenizer)

    def chunk(self, input_data: str | Sequence[str]) -> list[Chunk]:
        """Chunk either a single string or a list of page strings (1 element = 1 page)."""
        if input_data is None:
            return []

        if isinstance(input_data, str):
            if not input_data.strip():
                return []
            if len(input_data) > self.max_input_chars:
                raise ValueError(
                    f"Input length ({len(input_data)}) exceeds max_input_chars ({self.max_input_chars})."
                )
        else:
            pages = list(input_data)
            if not pages or all(not p.strip() for p in pages):
                return []
            total_len = sum(len(p) for p in pages) + max(0, len(pages) - 1)
            if total_len > self.max_input_chars:
                raise ValueError(
                    f"Joined input length ({total_len}) exceeds max_input_chars ({self.max_input_chars})."
                )
            input_data = pages

        # Stage 0: Header/Footer Normalizer (only active for list[str] with len >= 3)
        norm_doc = normalize_pages(
            input_data,
            remove_headers_footers=self.remove_headers_footers,
        )
        if not norm_doc.clean_text.strip():
            return []

        # Stage 1: Block Detection (table, list, heading, prose)
        blocks = detect_blocks(norm_doc.clean_text)
        if not blocks:
            return []

        # Stage 2A + Stage 3: Fake \n Repair, Clause Boundary, and Budget Packing
        packed = pack_blocks(
            blocks,
            norm_doc.clean_text,
            norm_doc.raw_text,
            norm_doc.offset_map,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            max_overlap_tokens=self.max_overlap_tokens,
            inject_headers=self.inject_headers,
            counter=self._counter,
        )

        results: list[Chunk] = []
        for idx, p in enumerate(packed):
            page_range = norm_doc.get_page_range(p.raw_start, p.raw_end)
            results.append(
                Chunk(
                    chunk_id=idx,
                    text=p.text,
                    contextual_text=p.contextual_text,
                    token_count=p.token_count,
                    block_type=p.block_type,
                    heading_path=list(p.heading_path),
                    page_range=page_range,
                    start_char=p.raw_start,
                    end_char=p.raw_end,
                    boundary_type=p.boundary_type,
                )
            )
        return results
