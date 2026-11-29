"""Tests for ClauseChunker, Citation Exactness, Zero-Crash Policy, and Thread-Safety."""

from concurrent.futures import ThreadPoolExecutor
import warnings

from hypothesis import given, settings, strategies as st
import pytest

from duckerchunk import ClauseChunker
from duckerchunk import boundary as boundary_mod
from duckerchunk.boundary import THAI_COMBINING_MARKS, split_clauses_with_spans


def test_chunk_size_validation_and_v02_profile_guard() -> None:
    with pytest.raises(ValueError, match="chunk_size must be >= 128"):
        ClauseChunker(chunk_size=64)

    with pytest.raises(NotImplementedError, match="v0.2"):
        ClauseChunker(profile="onnx-int8")


def test_zero_crash_on_empty_inputs() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chunker = ClauseChunker(chunk_size=128)
    assert chunker.chunk("") == []
    assert chunker.chunk("   \n\n  ") == []
    assert chunker.chunk([]) == []
    assert chunker.chunk(["", "   "]) == []


def test_citation_exactness_and_1_indexed_page_range() -> None:
    pages = [
        "รายงานบริษัท ประจำปี 2568\n# หมวด 1\nหากผู้เช่าไม่ชำระค่าเช่าภายในกำหนด 30 วัน ให้ถือว่าสัญญาสิ้นสุดลง\nหน้า 1",
        "รายงานบริษัท ประจำปี 2568\n| ข้อ | ค่าปรับ |\n| :--- | ---: |\n| 1 | 500 |\nหน้า 2",
        "รายงานบริษัท ประจำปี 2568\nเงื่อนไขเพิ่มเติม:\n- ข้อ ก ต้องแจ้งล่วงหน้า 15 วัน\nหน้า 3",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chunker = ClauseChunker(chunk_size=128)

    joined = "\n".join(pages)
    chunks = chunker.chunk(pages)
    assert len(chunks) >= 3
    for ch in chunks:
        assert ch.boundary_type == "RULE"
        assert ch.token_count <= 128
        assert joined[ch.start_char:ch.end_char] == ch.text
        assert ch.page_range is not None
        assert 1 <= ch.page_range[0] <= ch.page_range[1] <= 3


def test_multithreaded_execution_is_deterministic() -> None:
    text = (
        "# สัญญาจ้างทำของ\n"
        "หากผู้รับจ้างส่งมอบงานล่าช้ากว่ากำหนด ผู้ว่าจ้างมีสิทธิปรับเป็นรายวัน "
        "ทั้งนี้ไม่เกินร้อยละสิบของมูลค่าสัญญา เว้นแต่เกิดจากเหตุสุดวิสัย\n"
    ) * 5

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chunker = ClauseChunker(chunk_size=128)

    baseline = [(c.text, c.contextual_text, c.start_char, c.end_char) for c in chunker.chunk(text)]

    def worker(_: int):
        return [(c.text, c.contextual_text, c.start_char, c.end_char) for c in chunker.chunk(text)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(8)))

    for res in results:
        assert res == baseline


@settings(max_examples=25, deadline=None)
@given(
    pages=st.lists(
        st.text(alphabet="กขคงจฉชซดตถทธนบปผฝพฟภมยรลวศษสหอฮะาิีึืุูเแโใไั่้๊๋0123456789 \n|-", min_size=5, max_size=80),
        min_size=1,
        max_size=4,
    )
)
def test_property_exact_slice_and_token_invariant(pages: list[str]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chunker = ClauseChunker(chunk_size=128)
    joined = "\n".join(pages)
    chunks = chunker.chunk(pages)
    for ch in chunks:
        assert ch.token_count <= 128
        assert joined[ch.start_char:ch.end_char] == ch.text
        stripped = ch.text.lstrip()
        # Only assert no split between base char and combining mark (raw text itself may start a line/page with a combining mark)
        if stripped and ch.start_char > 0 and joined[ch.start_char - 1] not in ("\n", " ", "\t"):
            assert stripped[0] not in THAI_COMBINING_MARKS


def test_thai_pua_normalization_only_affects_contextual_text() -> None:
    # Legacy Thai PUA glyphs (e.g. \uF713 for ่, \uF701 for ิ, \u0E4D\u0E32 for ำ)
    raw = "หน\uF713า ๓ ส\u0E4D\u0E32นักงาน ก.พ.ร."
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chunker = ClauseChunker(chunk_size=128)
    chunks = chunker.chunk(raw)
    assert len(chunks) == 1
    ch = chunks[0]
    assert raw[ch.start_char:ch.end_char] == ch.text
    assert "\uF713" in ch.text
    assert "\uF713" not in ch.contextual_text
    assert "สำนักงาน" in ch.contextual_text


def test_legal_soft_boundary_hint_avoids_stranding_year_before_section() -> None:
    text = "ให้ใช้บังคับตามกฎกระทรวงฉบับเดิมไปพลางก่อน พระราชบัญญัติวิธีปฏิบัติราชการ พ.ศ. 2539 มาตรา 38 ให้มีผลใช้บังคับ"
    spans = split_clauses_with_spans(text)
    pieces = [text[s:e] for s, e in spans]
    # "มาตรา 38" should start a clause rather than leaving "2539" stranded without context
    assert any(p.startswith("มาตรา 38") for p in pieces)
    assert any(p.startswith("พระราชบัญญัติ") for p in pieces)


def test_pure_python_connective_fallback_when_crfcut_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(boundary_mod, "_get_crfcut_tokenizer", lambda: None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chunker = ClauseChunker(chunk_size=128)
    text = "ผู้เช่าต้องชำระค่าเช่าทุกเดือน หากผู้เช่าไม่ชำระภายในกำหนด ให้ถือว่าสัญญาสิ้นสุดลง"
    chunks = chunker.chunk(text)
    assert len(chunks) >= 1
    for ch in chunks:
        assert text[ch.start_char:ch.end_char] == ch.text
