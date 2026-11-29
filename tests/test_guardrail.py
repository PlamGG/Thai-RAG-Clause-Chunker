"""Tests for Stage 1 Rule Guardrail / Block Detection."""

from duckerchunk.guardrail import detect_blocks


def test_detects_table_without_blank_lines() -> None:
    md = (
        "# สรุปงบประมาณ\n"
        "รายละเอียดตาราง:\n"
        "| รายการ | จำนวน |\n"
        "| :--- | ---: |\n"
        "| ค่าเช่า | 10000 |\n"
        "| ค่าน้ำ | 500 |\n"
        "ข้อความสรุปท้ายตาราง"
    )
    blocks = detect_blocks(md)
    types = [b.block_type for b in blocks]
    assert types == ["prose", "table", "prose"]

    tbl = blocks[1]
    assert tbl.heading_path == ("สรุปงบประมาณ",)
    assert tbl.table_header_span is not None
    assert md[tbl.table_header_span[0]:tbl.table_header_span[1]] == "| รายการ | จำนวน |\n| :--- | ---: |"
    assert len(tbl.row_spans) == 2
    assert md[tbl.row_spans[0][0]:tbl.row_spans[0][1]] == "| ค่าเช่า | 10000 |"


def test_detects_giant_list_with_stem_and_continuation_lines() -> None:
    md = (
        "## เงื่อนไขสัญญา\n"
        "ผู้เช่าต้องปฏิบัติดังนี้:\n"
        "- ข้อหนึ่ง ผู้เช่าต้องชำระค่าเช่า\n"
        "ภายในวันที่ 5 ของทุกเดือน\n"
        "- ข้อสอง ห้ามดัดแปลงอาคาร\n"
        "โดยไม่ได้รับอนุญาตเป็นลายลักษณ์อักษร"
    )
    blocks = detect_blocks(md)
    assert len(blocks) == 1
    lst = blocks[0]
    assert lst.block_type == "list"
    assert lst.heading_path == ("เงื่อนไขสัญญา",)
    assert lst.list_stem_span is not None
    assert md[lst.list_stem_span[0]:lst.list_stem_span[1]] == "ผู้เช่าต้องปฏิบัติดังนี้:"
    assert len(lst.item_spans) == 2
    assert "ภายในวันที่ 5 ของทุกเดือน" in md[lst.item_spans[0][0]:lst.item_spans[0][1]]


def test_detects_nested_two_level_list_without_breaking_parent_item() -> None:
    md = (
        "1. เอกสารประกอบการสมัคร:\n"
        "  - สำเนาบัตรประชาชน\n"
        "  - สำเนาทะเบียนบ้าน\n"
        "2. ค่าธรรมเนียมการสมัคร 500 บาท"
    )
    blocks = detect_blocks(md)
    assert len(blocks) == 1
    lst = blocks[0]
    assert lst.block_type == "list"
    assert len(lst.item_spans) == 2
    first_item = md[lst.item_spans[0][0]:lst.item_spans[0][1]]
    assert "สำเนาบัตรประชาชน" in first_item
    assert "สำเนาทะเบียนบ้าน" in first_item


def test_heading_hierarchy_updates_correctly() -> None:
    md = (
        "# หมวด 1\n"
        "ข้อความ 1\n"
        "## ส่วน 1.1\n"
        "ข้อความ 2\n"
        "## ส่วน 1.2\n"
        "ข้อความ 3\n"
        "# หมวด 2\n"
        "ข้อความ 4"
    )
    blocks = detect_blocks(md)
    assert [b.heading_path for b in blocks] == [
        ("หมวด 1",),
        ("หมวด 1", "ส่วน 1.1"),
        ("หมวด 1", "ส่วน 1.2"),
        ("หมวด 2",),
    ]


def test_thai_plain_headings_without_hash_populate_heading_path() -> None:
    md = (
        "หมวด 1 บททั่วไป\n"
        "ส่วนที่ 1 นิยาม\n"
        "มาตรา 4 ในพระราชบัญญัตินี้\n"
        "ข้อ 1.1 การยื่นคำขอต้องทำเป็นหนังสือ\n"
        "ผู้ยื่นคำขอต้องแนบสำเนาบัตรประชาชน"
    )
    blocks = detect_blocks(md)
    assert len(blocks) == 2
    assert blocks[0].heading_path == ("หมวด 1 บททั่วไป", "ส่วนที่ 1 นิยาม", "มาตรา 4")
    assert "มาตรา 4 ในพระราชบัญญัตินี้" in md[blocks[0].clean_start:blocks[0].clean_end]
    assert blocks[1].heading_path == ("หมวด 1 บททั่วไป", "ส่วนที่ 1 นิยาม", "ข้อ 1.1 การยื่นคำขอต้องทำเป็นหนังสือ")
    assert "ผู้ยื่นคำขอต้องแนบสำเนาบัตรประชาชน" in md[blocks[1].clean_start:blocks[1].clean_end]


def test_wrapped_heading_split_before_combining_mark_is_merged() -> None:
    md = (
        "## บทที่ 23 เชื่อมต่อกับฐานข้อม\n"
        "ูล SQLite ใน Python 3\n"
        "การเชื่อมต่อฐานข้อมูลทำได้ง่ายมาก"
    )
    blocks = detect_blocks(md)
    assert len(blocks) == 1
    assert blocks[0].heading_path == ("บทที่ 23 เชื่อมต่อกับฐานข้อมูล SQLite ใน Python 3",)
    assert md[blocks[0].clean_start:blocks[0].clean_end] == "การเชื่อมต่อฐานข้อมูลทำได้ง่ายมาก"


def test_fenced_code_block_ignores_hash_comments_tables_and_lists_fm14() -> None:
    md = (
        "# คู่มือการใช้งาน\n"
        "```python\n"
        "# นี่คือคอมเมนต์ในโค้ด ไม่ใช่ Heading\n"
        "- ไม่ใช่ list item\n"
        "| a | b |\n"
        "| --- | --- |\n"
        "x = 1\n"
        "```\n"
        "คำอธิบายหลังโค้ด"
    )
    blocks = detect_blocks(md)
    assert len(blocks) == 1
    assert blocks[0].block_type == "prose"
    assert blocks[0].heading_path == ("คู่มือการใช้งาน",)
    assert "# นี่คือคอมเมนต์ในโค้ด ไม่ใช่ Heading" in md[blocks[0].clean_start:blocks[0].clean_end]
