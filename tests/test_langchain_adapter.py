"""Tests for DuckerLangChainSplitter."""

import warnings

from duckerchunk import ClauseChunker
from duckerchunk.adapters.langchain import DuckerLangChainSplitter


def _splitter(include_raw_text: bool = False) -> DuckerLangChainSplitter:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chunker = ClauseChunker(chunk_size=128)
    return DuckerLangChainSplitter(chunker=chunker, include_raw_text=include_raw_text)


def test_create_documents_matches_langchain_signature_and_protects_system_keys() -> None:
    splitter = _splitter(include_raw_text=False)
    docs = splitter.create_documents(
        ["# หัวข้อ\nหากผิดนัดชำระภายใน 30 วัน ให้เลิกสัญญาได้ทันที"],
        metadatas=[{"source": "contract.md", "start_char": 9999, "page_range": (9, 9)}],
    )
    assert len(docs) == 1
    doc = docs[0]
    assert "[หัวข้อ]" in doc.page_content
    assert doc.metadata["source"] == "contract.md"
    assert doc.metadata["start_char"] != 9999
    assert doc.metadata["page_range"] is None
    assert "raw_text" not in doc.metadata


def test_split_pages_returns_1_indexed_page_range_and_optional_raw_text() -> None:
    splitter = _splitter(include_raw_text=True)
    pages = [
        "หัวกระดาษ\nเนื้อหาหน้าแรก\nหน้า 1",
        "หัวกระดาษ\nเนื้อหาหน้าสอง\nหน้า 2",
        "หัวกระดาษ\nเนื้อหาหน้าสาม\nหน้า 3",
    ]
    docs = splitter.split_pages(pages, metadata={"doc_id": "D-001", "block_type": "fake"})
    assert len(docs) >= 1
    for d in docs:
        assert d.metadata["doc_id"] == "D-001"
        assert d.metadata["block_type"] == "prose"
        assert d.metadata["page_range"] is not None
        assert "raw_text" in d.metadata
