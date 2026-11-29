"""Tests for Stage 0 Header/Footer Normalizer and OffsetMap."""

from hypothesis import given, strategies as st

from duckerchunk.normalizer import OffsetMap, normalize_pages


def test_str_input_skips_header_removal_and_page_range_is_none() -> None:
    text = "Header\nเนื้อหาหน้า 1\nHeader\nเนื้อหาหน้า 2"
    doc = normalize_pages(text)
    assert doc.raw_text == text
    assert doc.clean_text == text
    assert doc.page_char_ranges is None
    assert doc.removed_lines_count == 0
    assert doc.get_page_range(0, len(text)) is None


def test_min_page_guard_skips_removal_for_two_pages() -> None:
    pages = [
        "บริษัท กขค จำกัด\nเนื้อหาหน้าที่ 1\nหน้า 1/2",
        "บริษัท กขค จำกัด\nเนื้อหาหน้าที่ 2\nหน้า 2/2",
    ]
    doc = normalize_pages(pages)
    assert doc.removed_lines_count == 0
    assert doc.clean_text == "\n".join(pages)
    assert doc.get_page_range(0, 5) == (1, 1)
    assert doc.get_page_range(0, len(doc.raw_text)) == (1, 2)


def test_removes_repeated_headers_footers_with_digit_masking_on_3_plus_pages() -> None:
    pages = [
        "# รายงานประจำปี 2568\nเนื้อหาส่วนที่ 1\nหน้า 1/3",
        "# รายงานประจำปี 2568\nเนื้อหาส่วนที่ 2\nหน้า 2/3",
        "# รายงานประจำปี 2568\nเนื้อหาส่วนที่ 3\nหน้า 3/3",
    ]
    doc = normalize_pages(pages)
    assert doc.removed_lines_count == 6
    assert "รายงานประจำปี" not in doc.clean_text
    assert "หน้า 1/3" not in doc.clean_text
    assert "เนื้อหาส่วนที่ 1" in doc.clean_text
    assert "เนื้อหาส่วนที่ 3" in doc.clean_text

    # Verify exact slice mapping back to raw_text across pages
    idx = doc.clean_text.index("เนื้อหาส่วนที่ 2")
    raw_s, raw_e = doc.offset_map.map_span(idx, idx + len("เนื้อหาส่วนที่ 2"))
    assert doc.raw_text[raw_s:raw_e] == "เนื้อหาส่วนที่ 2"
    assert doc.get_page_range(raw_s, raw_e) == (2, 2)


def test_cross_page_span_maps_to_exact_raw_text_with_footer_included() -> None:
    pages = [
        "หัวกระดาษ\nประโยคเริ่มต้นในหน้าหนึ่ง\nหน้า 1",
        "หัวกระดาษ\nต่อท้ายในหน้าสอง\nหน้า 2",
        "หัวกระดาษ\nจบบทความในหน้าสาม\nหน้า 3",
    ]
    doc = normalize_pages(pages)
    s_idx = doc.clean_text.index("ประโยคเริ่มต้น")
    e_idx = doc.clean_text.index("ต่อท้ายในหน้าสอง") + len("ต่อท้ายในหน้าสอง")
    raw_s, raw_e = doc.offset_map.map_span(s_idx, e_idx)
    raw_slice = doc.raw_text[raw_s:raw_e]
    assert raw_slice.startswith("ประโยคเริ่มต้น")
    assert raw_slice.endswith("ต่อท้ายในหน้าสอง")
    assert doc.get_page_range(raw_s, raw_e) == (1, 2)


def test_skips_table_and_list_lines_at_page_edges() -> None:
    pages = [
        "| คอลัมน์ 1 | คอลัมน์ 2 |\nเนื้อหาเฉพาะหน้าหนึ่ง\n- รายการซ้ำ",
        "| คอลัมน์ 1 | คอลัมน์ 2 |\nเนื้อหาเฉพาะหน้าสอง\n- รายการซ้ำ",
        "| คอลัมน์ 1 | คอลัมน์ 2 |\nเนื้อหาเฉพาะหน้าสาม\n- รายการซ้ำ",
    ]
    doc = normalize_pages(pages)
    assert doc.removed_lines_count == 0
    assert doc.clean_text == doc.raw_text


def test_flag_disables_header_footer_removal() -> None:
    pages = [
        "Header\nA\nFooter 1",
        "Header\nB\nFooter 2",
        "Header\nC\nFooter 3",
    ]
    doc = normalize_pages(pages, remove_headers_footers=False)
    assert doc.removed_lines_count == 0
    assert doc.clean_text == doc.raw_text


@given(
    pages=st.lists(
        st.lists(st.text(alphabet="กขคงจฉชซญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮเแโใไะาิีึืุูั่้๊๋็์ 0123456789\n", min_size=1, max_size=20), min_size=1, max_size=5).map(lambda ls: "".join(ls)),
        min_size=1,
        max_size=6,
    )
)
def test_property_offset_map_always_produces_valid_raw_slice(pages: list[str]) -> None:
    doc = normalize_pages(pages)
    if not doc.clean_text:
        return
    raw_s, raw_e = doc.offset_map.map_span(0, len(doc.clean_text))
    assert 0 <= raw_s <= raw_e <= len(doc.raw_text)
    assert doc.raw_text[raw_s:raw_e]
