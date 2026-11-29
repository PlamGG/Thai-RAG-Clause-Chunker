"""LangChain adapter for duckerchunk."""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.documents import Document

from duckerchunk.chunker import Chunk, ClauseChunker

_SYSTEM_METADATA_KEYS = frozenset(
    {
        "start_char",
        "end_char",
        "page_range",
        "block_type",
        "token_count",
        "heading_path",
        "raw_text",
    }
)


class DuckerLangChainSplitter:
    """Drop-in LangChain splitter wrapping ClauseChunker."""

    def __init__(
        self,
        chunker: ClauseChunker | None = None,
        include_raw_text: bool = False,
    ) -> None:
        self.chunker = chunker if chunker is not None else ClauseChunker()
        self.include_raw_text = include_raw_text

    def _build_document(self, chunk: Chunk, doc_metadata: dict[str, Any] | None) -> Document:
        meta: dict[str, Any] = {}
        if doc_metadata:
            for k, v in doc_metadata.items():
                if k not in _SYSTEM_METADATA_KEYS:
                    meta[k] = v

        meta["start_char"] = chunk.start_char
        meta["end_char"] = chunk.end_char
        meta["heading_path"] = chunk.heading_path
        meta["page_range"] = chunk.page_range
        meta["block_type"] = chunk.block_type
        meta["token_count"] = chunk.token_count
        if self.include_raw_text:
            meta["raw_text"] = chunk.text

        return Document(page_content=chunk.contextual_text, metadata=meta)

    def create_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> list[Document]:
        """Split single-string documents into LangChain Documents (page_range=None)."""
        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError(
                f"Length of metadatas ({len(metadatas)}) must match texts ({len(texts)})."
            )

        docs: list[Document] = []
        for idx, text in enumerate(texts):
            doc_meta = metadatas[idx] if metadatas is not None else None
            for chunk in self.chunker.chunk(text):
                docs.append(self._build_document(chunk, doc_meta))
        return docs

    def split_pages(
        self,
        pages: Sequence[str],
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Split a page-by-page document (list[str]) into LangChain Documents with page_range."""
        docs: list[Document] = []
        for chunk in self.chunker.chunk(list(pages)):
            docs.append(self._build_document(chunk, metadata))
        return docs
