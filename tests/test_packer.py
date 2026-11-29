"""Tests for Stage 3 Smart Chunk Packer & Budget Invariants."""

import warnings

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from duckerchunk.boundary import THAI_COMBINING_MARKS, repair_fake_newlines, snap_grapheme_boundary
from duckerchunk.guardrail import detect_blocks
from duckerchunk.normalizer import normalize_pages
from duckerchunk.packer import TokenCounter, _grapheme_safe_split_by_budget, pack_blocks


def _counter() -> TokenCounter:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TokenCounter("default")


def test_table_splits_by_row_and_repeats_header_only_in_contextual_text() -> None:
    rows = "\n".join(f"| รายการที่ {i} | รายละเอียดค่าใช้จ่ายประจำเดือน | {i * 1000} |" for i in range(1, 15))
    md = f"# ตารางค่าใช้จ่าย\n| ลำดับ | รายละเอียด | จำนวนเงิน |\n| :--- | :--- | ---: |\n{rows}"
    doc = normalize_pages(md)
    blocks = detect_blocks(doc.clean_text)
    counter = _counter()

    chunks = pack_blocks(
        blocks,
        doc.clean_text,
        doc.raw_text,
        doc.offset_map,
        chunk_size=128,
        chunk_overlap=1,
        max_overlap_tokens=32,
        inject_headers=True,
        counter=counter,
    )
    assert len(chunks) >= 2
    for ch in chunks:
        assert ch.token_count <= 128
        assert doc.raw_text[ch.raw_start:ch.raw_end] == ch.text
        assert "| ลำดับ | รายละเอียด | จำนวนเงิน |" in ch.contextual_text
        assert "| ลำดับ | รายละเอียด | จำนวนเงิน |" not in ch.text


def test_list_repeats_stem_and_repairs_fake_newline_in_contextual_text() -> None:
    items = "\n".join(
        f"- ข้อย่อยที่ {i} ผู้เช่าจะต้องดูแลรักษาความสะอาดของพื้นที่ส่วนกลางและ\nทรัพย์สินของอาคารอย่างสม่ำเสมอ"
        for i in range(1, 10)
    )
    md = f"ข้อกำหนดมีดังนี้:\n{items}"
    doc = normalize_pages(md)
    blocks = detect_blocks(doc.clean_text)
    counter = _counter()

    chunks = pack_blocks(
        blocks,
        doc.clean_text,
        doc.raw_text,
        doc.offset_map,
        chunk_size=128,
        chunk_overlap=1,
        max_overlap_tokens=32,
        inject_headers=True,
        counter=counter,
    )
    assert len(chunks) >= 2
    for ch in chunks:
        assert ch.token_count <= 128
        assert doc.raw_text[ch.raw_start:ch.raw_end] == ch.text
        assert "ข้อกำหนดมีดังนี้:" in ch.contextual_text
        assert "ข้อกำหนดมีดังนี้:" not in ch.text
        assert "ส่วนกลางและทรัพย์สิน" in ch.contextual_text


def test_oversized_table_header_downgrades_to_prose_without_exceeding_chunk_size() -> None:
    wide_header = "| " + " | ".join(f"หัวคอลัมน์ยาวมากลำดับที่_{i}" for i in range(25)) + " |"
    wide_sep = "| " + " | ".join(":---" for _ in range(25)) + " |"
    wide_row = "| " + " | ".join(f"ข้อมูล_{i}" for i in range(25)) + " |"
    md = f"# หัวข้อหลัก > หัวข้อย่อย\n{wide_header}\n{wide_sep}\n{wide_row}"
    doc = normalize_pages(md)
    blocks = detect_blocks(doc.clean_text)
    counter = _counter()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        chunks = pack_blocks(
            blocks,
            doc.clean_text,
            doc.raw_text,
            doc.offset_map,
            chunk_size=128,
            chunk_overlap=0,
            max_overlap_tokens=0,
            inject_headers=True,
            counter=counter,
        )
        assert any("downgrading table block" in str(item.message) for item in w)

    assert len(chunks) >= 1
    for ch in chunks:
        assert ch.block_type == "prose"
        assert ch.token_count <= 128
        assert doc.raw_text[ch.raw_start:ch.raw_end] == ch.text


def test_single_oversized_row_respects_hard_invariant_fm12() -> None:
    long_val = "ข้อความยาวมากในแถวตารางเดียว " * 30
    md = f"| ชื่อ | รายละเอียด |\n| :--- | :--- |\n| ข้อ 1 | {long_val} |"
    doc = normalize_pages(md)
    blocks = detect_blocks(doc.clean_text)
    counter = _counter()

    chunks = pack_blocks(
        blocks,
        doc.clean_text,
        doc.raw_text,
        doc.offset_map,
        chunk_size=128,
        chunk_overlap=0,
        max_overlap_tokens=0,
        inject_headers=True,
        counter=counter,
    )
    assert len(chunks) >= 2
    for ch in chunks:
        assert ch.token_count <= 128
        assert doc.raw_text[ch.raw_start:ch.raw_end] == ch.text


def test_paragraph_aware_packing_flushes_before_splitting_next_section() -> None:
    counter = _counter()
    sec1_unit = "มาตรา 1 ผู้เช่าต้องชำระค่าเช่าภายในกำหนดสามสิบวัน "
    sec1 = sec1_unit * 12  # ~250 tokens
    sec2_unit = "มาตรา 2 หากผู้เช่าผิดนัดให้ถือว่าสัญญาสิ้นสุดลงทันที "
    sec2 = sec2_unit * 9   # ~190 tokens
    assert 200 <= counter.count(sec1) <= 300
    assert 150 <= counter.count(sec2) <= 250

    md = f"{sec1.strip()}\n\n{sec2.strip()}"
    doc = normalize_pages(md)
    blocks = detect_blocks(doc.clean_text)

    chunks = pack_blocks(
        blocks,
        doc.clean_text,
        doc.raw_text,
        doc.offset_map,
        chunk_size=384,
        chunk_overlap=1,
        max_overlap_tokens=96,
        inject_headers=False,
        counter=counter,
    )
    assert len(chunks) == 2
    assert sec1.strip() in chunks[0].contextual_text
    assert sec2.strip() in chunks[1].contextual_text
    assert chunks[0].token_count <= 384
    assert chunks[1].token_count <= 384


def test_grapheme_safe_snapping_prevents_leading_combining_marks() -> None:
    counter = _counter()
    # Regression samples from OOD Noisy books where newlines appeared before combining marks
    noisy_samples = [
        "ต\n๊ะเล็กทั้งสี่มุม ที่ฝาผนังด้าน",
        "ค\n\nุณหลวงบ้าง ถ้ามิฉะนั้นคุณหลวงอ",
        "ไบนาร\nีไฟล์ในภาษาไพทอน",
        "ได้ย\nินเพลง เธอเป็นวันทองของใครมา",
    ]
    for sample in noisy_samples:
        repaired = repair_fake_newlines(sample)
        assert "\n" not in repaired.text
        assert repaired.text[0] not in THAI_COMBINING_MARKS

    # Force tight fallback sub-splitting (budget=64) across combining marks
    long_thai = "โต๊ะเล็กทั้งสี่มุมคุณหลวงบ้างได้ยินเพลงไบนารีไฟล์ " * 25
    doc = normalize_pages(long_thai)
    blocks = detect_blocks(doc.clean_text)
    chunks = pack_blocks(
        blocks,
        doc.clean_text,
        doc.raw_text,
        doc.offset_map,
        chunk_size=128,
        chunk_overlap=0,
        max_overlap_tokens=0,
        inject_headers=False,
        counter=counter,
    )
    assert len(chunks) >= 2
    for ch in chunks:
        assert ch.token_count <= 128
        assert doc.raw_text[ch.raw_start:ch.raw_end] == ch.text
        assert ch.text.lstrip()[0] not in THAI_COMBINING_MARKS

    # Direct helper test at tight budget=64
    sub_spans = _grapheme_safe_split_by_budget("โต๊ะเล็กทั้งสี่มุม" * 15, max_tokens=64, counter=counter)
    for s, e in sub_spans:
        assert ("โต๊ะเล็กทั้งสี่มุม" * 15)[s] not in THAI_COMBINING_MARKS


def test_universal_tokenizer_adapter_all_modes(tmp_path) -> None:
    # 1. Default heuristic
    tc_def = _counter()
    assert tc_def.count("ทดสอบ") >= 1

    # 2. Offline guard: non-existent model string must raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Online model downloading is disabled"):
        TokenCounter("BAAI/bge-m3")

    # 3. Local tokenizer.json via tokenizers
    tok = Tokenizer(models.WordLevel(vocab={"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_file = tmp_path / "tokenizer.json"
    tok.save(str(tok_file))
    tc_json = TokenCounter(tok_file)
    assert tc_json.count("hello world") == 2

    # 4. Callable[[str], int]
    tc_fn = TokenCounter(lambda s: len(s.split()))
    assert tc_fn.count("one two three") == 3

    # 5. Duck-typed objects: tiktoken-style & transformers-style
    class _TiktokenMock:
        def encode(self, text: str) -> list[int]:
            return [1] * len(text.split())

    class _TransformersMock:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [1] * (len(text.split()) + (2 if add_special_tokens else 0))

    assert TokenCounter(_TiktokenMock()).count("a b") == 2
    assert TokenCounter(_TransformersMock()).count("a b") == 2


def test_digit_join_kv_guard_and_number_word_snapping() -> None:
    # Digit + \n + Digit joins without space
    rep_year = repair_fake_newlines("เกิดเหตุใน พ.ศ. 25\n60 ที่กรุงเทพ")
    assert "2560" in rep_year.text

    # Bullet-less Key-Value / repeated prefix lines keep space instead of concatenating
    rep_kv = repair_fake_newlines("ประเภทBMX 2 เหรียญทอง\nประเภทเสือภูเขา 4 เหรียญทอง")
    assert "เหรียญทอง ประเภทเสือภูเขา" in rep_kv.text

    # Number/Latin word snapping avoids splitting mid-number or mid-word
    s = "รหัสอ้างอิง 1234567890 และ PythonEngine"
    idx_mid_num = s.index("567")
    snapped_num = snap_grapheme_boundary(s, idx_mid_num, min_idx=0)
    assert s[snapped_num:].startswith("1234567890")
    idx_mid_word = s.index("Engine")
    snapped_word = snap_grapheme_boundary(s, idx_mid_word, min_idx=0)
    assert s[snapped_word:].startswith("PythonEngine")
