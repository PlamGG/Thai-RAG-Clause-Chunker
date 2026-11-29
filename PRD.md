# Product Requirements Document (PRD): Thai-RAG-Clause-Chunker (v1.8.6-Final)

> **Project:** `Thai-RAG-Clause-Chunker` | **Package:** `duckerchunk` | **Repo:** `DuckerMaster/Thai-RAG-Clause-Chunker`

> **สถานะเอกสาร:** Final v1.8.6 (Production-First Specification — Zero-ML v0.1 & v1.0 Roadmap)  
> **Status Tag Policy:** ตัวเลขประสิทธิภาพทั้งหมดในเอกสารนี้เป็นเป้าหมายที่ยังไม่ได้วัดผลจริง (`[Target]`) หรือข้อเสนอแนะเชิงเกณฑ์ (`[Proposed]`) ห้ามถือเป็นตัวเลขที่วัดได้จริง (`[Measured]`) จนกว่าจะผ่านการรัน Benchmark อย่างเป็นทางการ  
> **บริบทการพัฒนา:** นักพัฒนาเดี่ยว (Solo Developer), ทำงานแบบ CPU-only / On-Premise  
> **Positioning:** **Production-Ready Thai RAG Ingest Chunker: ซ่อม PDF Noise, รักษาตาราง/ลิสต์, อ้างอิงที่มาได้ (หน้า/Offset), CPU-only, On-Premise** — จิ๊กซอว์ใน Pipeline มาตรฐาน:  
> `Docling / PyMuPDF4LLM` $\to$ **`duckerchunk (CPU-only)`** $\to$ `BAAI/bge-m3` $\to$ `Qwen / Typhoon`
>
> **แผนปล่อย 3 รุ่น (Release Strategy):**
> * **v0.1 (Zero-ML — ปล่อยได้เลย):** Stage 0 Normalizer + Stage 1 Guardrail + Fake `\n` Repair + Rule-based Boundary + Stage 3 Packer + LangChain Adapter
> * **v0.2 (Neural — มีเงื่อนไขเข้า):** Optional Plug-in (ดูรายละเอียดทั้งหมดใน [RFC-v0.2-neural.md](docs/RFC-v0.2-neural.md)) — ทำเฉพาะเมื่อ Boundary Error เป็นสาเหตุหลัก **$\ge 40\%$** จาก Error Analysis 50 เคสที่ v0.1 พลาดบนชุด Noisy
> * **v1.0 (Polish):** HF Spaces Demo, `README.md` Before/After, และ Regex หัวข้อไทย (หากไม่มีหลักฐานว่า Boundary เป็นปัญหา ให้ปล่อย Rule-Only เป็น v1.0)

---

## สารบัญ (Table of Contents)
1. [ข้อมูลพื้นฐาน ขอบเขต และปรัชญาโครงการ](#1-ข้อมูลพื้นฐาน-ขอบเขต-และปรัชญาโครงการ)
2. [สถาปัตยกรรมและ Pipeline (Normalizer, Guardrail, Boundary & Packer)](#2-สถาปัตยกรรมและ-pipeline-normalizer-guardrail-boundary--packer)
3. [API Contract, Output Schema & LangChain Adapter](#3-api-contract-output-schema--langchain-adapter)
4. [Baselines มาตรฐานการประเมินผล และ Gate G1](#4-baselines-มาตรฐานการประเมินผล-และ-gate-g1)
5. [ขอบเขต v0.1 / v1.0 โครงสร้างโฟลเดอร์ และ Failure Mode Catalog](#5-ขอบเขต-v01--v10-โครงสร้างโฟลเดอร์-และ-failure-mode-catalog)

---

## 1. ข้อมูลพื้นฐาน ขอบเขต และปรัชญาโครงการ

### 1.1 ปัญหาหลัก (Problem Statement)
ขั้นตอน Data Ingestion ของระบบ RAG ภาษาไทยมักสูญเสียความแม่นยำเพราะตัวแบ่งข้อความ (Text Splitter) ไม่เข้าใจโครงสร้างภาษาไทยและขยะจากเอกสาร PDF จริง:
* **Evidence Fragmentation Problem:** ตัวตัดตามจำนวนตัวอักษร (`RecursiveCharacterTextSplitter`) ตัดข้อความไทยขาดกลางคำ สระลอยหลุด หรือตัดแยกประโยคหลักฐานออกจากบริบทสำคัญ (เช่น แยกประโยคเงื่อนไข *"หากผู้เช่าไม่ชำระภายใน 30 วัน..."* ออกจากผลลัพธ์ *"ให้ถือว่าสัญญาสิ้นสุดลง"*) ทำให้ Retriever ค้นคืนข้อมูลไม่ครบถ้วน
* **PDF/OCR Noise Fragility:** เอกสารที่สกัดด้วย `PyMuPDF4LLM` หรือ `Docling` มักมี Fake `\n`, ช่องว่างขาดหาย (Space Dropping) และ Header/Footer แทรก ทำให้ตัวตัดแบบ Rule-based ตัดผิดตำแหน่งทั้งหน้า
* **Structural Destruction:** ตาราง Markdown และรายการแจกแจงยาว (Giant Lists) ถูกหั่นกลางคันโดยไม่คงหัวตารางหรือประโยคนำรายการไว้ ทำให้ Chunk ส่วนล่างขาดบริบทเมื่อทำ Vector Search

### 1.2 ขอบเขตงานและสิ่งที่ไม่ทำ (Scope & Non-Goals)
* **In-Scope (v0.1 Zero-ML):**
  * **Stage 0 (Header/Footer Normalizer):** ลบ Header/Footer/เลขหน้าซ้ำข้ามหน้า (ข้ามเฉพาะโครงสร้างตาราง (`|`) และลิสต์; ลบ Heading/Bold ขอบบน-ล่างที่ซ้ำข้ามหน้าได้) พร้อม Offset Map กลับข้อความดิบ
  * **Stage 1 (Rule Guardrail / Block Detection < 1 ms):** ตรวจจับและแยกโครงสร้างตาราง Markdown (`table`), รายการแจกแจง (`list` พร้อม List Stem และ Continuation Lines), และ Headings (`heading_path`)
  * **Fake `\n` Repair & Rule-based Boundary:** ซ่อมบรรทัดขาดปลอมเฉพาะใน Plain Prose และ Continuation Lines ภายในข้อย่อยของ Giant List หลัง Stage 1 + `PyThaiNLP crfcut` + Connective Rules
  * **Stage 3 (Smart Chunk Packer & Budget Splitter):** ตัดแบ่งแถวตาราง/ข้อย่อยลิสต์ และรวม Clause ตามงบ `content_budget` หลังหัก `heading_path` และ `block_prefix_tokens`, คุม Overlap และรองรับ Air-gapped Tokenizer
  * **Adapters:** `DuckerLangChainSplitter` (Must)
* **In-Scope (v0.2 Neural — Optional Plug-in):**
  * ดูรายละเอียดทั้งหมดใน [docs/RFC-v0.2-neural.md](docs/RFC-v0.2-neural.md)
* **Non-Goals (ไม่ทำในโปรเจกต์นี้):**
  * **ไม่แปลง PDF เป็น Markdown เอง:** รับ Input เป็น Text/Markdown ที่ผ่าน Parser (`Docling` / `PyMuPDF4LLM`) แล้วเท่านั้น
  * **ไม่เรียก External LLM API:** ทำงานแบบ On-Premise 100% เพื่อความปลอดภัยด้าน PDPA และลด Latency/Cost
  * **ไม่เขียน Heuristic เดาตารางแบบ Space-aligned:** หาก `PyMuPDF` แตกตารางเป็นข้อความเรียงเดี่ยวที่ไม่ใช่ Markdown Table จะไม่เขียน Regex เดาโครงสร้างตารางเอง *(ระบุเป็น Known Limitation)*

---

## 2. สถาปัตยกรรมและ Pipeline (Normalizer, Guardrail, Boundary & Packer)

```text
Input: str หรือ list[str] (1 element = 1 หน้า จาก Docling / PyMuPDF4LLM)
   │
   ▼
[Stage 0: Header/Footer Normalizer (Zero-ML, CPU)]
   ├── ทำงานเฉพาะเมื่อ Input เป็น list[str] และ len(pages) >= 3 (1–2 หน้าข้ามการลบ แต่ยังคืน page_range)
   ├── ลบ Header / Footer / เลขหน้าที่ซ้ำข้ามหน้าเกินสัดส่วนที่กำหนด (ข้ามเฉพาะโครงสร้างตาราง (|) และลิสต์; ลบ Heading/Bold ขอบบน-ล่างที่ซ้ำข้ามหน้าได้; มี Flag ปิดได้)
   └── สร้าง Character Offset Map กลับไปข้อความดิบ (joined_raw_text = "\n".join(pages))
   │
   ▼
[Stage 1: Rule Guardrail / Block Detection (< 1 ms บน CPU)]
   ├── ตรวจจับและแยก Block: Markdown Table, Giant List (พร้อม List Stem + Continuation Lines), Headings (heading_path)
   ├── ส่ง Plain Prose และ List Continuation Lines เข้า Stage 2A
   └── ส่งตารางและหัวข้อผ่านไปประกอบและตัดแบ่งตามงบใน Stage 3
   │
   ▼
[Stage 2A: Fake \n Repair + Rule-based Boundary (v0.1 Default: profile="rule")]
   ├── ซ่อมบรรทัดขาดปลอม (Fake \n) เฉพาะใน Plain Prose และ Continuation Lines ของ Giant List หลัง Stage 1
   ├── ปรับปรุง Offset Map (รองรับ Insert/Delete/Replace จากการรวมบรรทัดภาษาไทย)
   └── ตัดขอบเขตด้วย PyThaiNLP crfcut (Thread-safe ผ่าน threading.local) + Connective Rules
       *(หมายเหตุ: Stage 2B Neural Plug-in เป็น Optional สำหรับ v0.2 ใน RFC-v0.2-neural.md)*
   │
   ▼
[Stage 3: Smart Chunk Packer & Budget Splitter]
   ├── ตัดแบ่งแถวตาราง (แทรกซ้ำหัวตาราง), ตัดแบ่งข้อย่อยลิสต์ (แทรกซ้ำ List Stem) และรวม Clause ตาม content_budget
   ├── Overlap: ระดับ Clause เฉพาะ prose + เพดาน max_overlap_tokens (Default 25% ของ chunk_size)
   └── Offline / Air-gapped Tokenizer: Default เป็น Lightweight Offline Fallback
         • รองรับการส่ง Local Path ของ BAAI/bge-m3 tokenizer.json ผ่านไลบรารี tokenizers โดยตรง
   │
   ▼
List[Chunk] (text, contextual_text, start_char, end_char, token_count, heading_path, page_range, block_type, boundary_type)
```

### 2.1 รายละเอียดเชิงเทคนิคแต่ละขั้น
* **Stage 0: Header/Footer Normalizer (Zero-ML)**
  * **Input Handling (`str` vs `list[str]`):**
    * `str` (ข้อความก้อนเดียว): **ไม่รัน**การลบ Header/Footer ข้ามหน้า และ `page_range` เป็น `None`
    * `list[str]` (1 element = 1 หน้า): เปิดใช้งานการลบ Header / Footer / เลขหน้าที่ซ้ำข้ามหน้าเฉพาะเมื่อ **`len(pages) >= 3`** (หากมี 1–2 หน้า ให้ข้ามการลบ Header/Footer เพื่อป้องกันการลบเนื้อหาจริง แต่ยังคืนค่า `page_range` แบบ 1-indexed ตามปกติ) โดย **ข้ามเฉพาะโครงสร้างตาราง (`|`) และลิสต์ ส่วน Heading/Bold ที่อยู่ขอบบน-ล่างสุดของหน้าและซ้ำข้ามหน้าเกินสัดส่วนที่กำหนดยังลบได้** พร้อมใช้ **Digit Masking** (`<NUM>`) เพื่อจับเลขหน้าที่เปลี่ยนค่าได้ (`หน้า 1/10`, `หน้า 2/10`)
* **Stage 1: Rule Guardrail / Block Detection (< 1 ms บน CPU)**
  * **หน้าที่หลัก:** ตรวจจับและแยกโครงสร้างเอกสารเป็นบล็อก (`table`, `list`, `heading`, `prose`) เท่านั้น **ยังไม่ตัดแบ่งตามงบ Token** เพื่อรอให้ Stage 2A ซ่อม Fake `\n` และให้ Stage 3 คำนวณงบจริงทีเดียว
  * **Markdown Table Detector:** ตรวจจับตาราง Markdown แยก Header Row + Separator Row (`block_prefix`) ออกจาก Data Rows
  * **Giant List Detector:** ตรวจจับรายการแจกแจง (`-`, `*`, `1.`, `1)`) แยกประโยคนำรายการ (**List Stem**) ออกจากข้อย่อย พร้อมรวม **Continuation Lines** (บรรทัดต่อของข้อย่อยที่ไม่ขึ้นต้นด้วย Bullet, เลขข้อ, Heading หรือบรรทัดว่าง) ให้อยู่ในข้อย่อยเดิมก่อนส่งต่อ
  * **Headings:** เก็บ Markdown Headings (`#`, `##`, `###`) เป็น `heading_path`
* **Fake `\n` Repair & Rule-based Boundary (`boundary.py`)**
  * **ลำดับการทำงาน:** ซ่อม Fake `\n` **หลัง** Stage 1 โดยทำเฉพาะใน **Plain Prose** และ **Continuation Lines ภายในข้อย่อยของ Giant List** (ตอนประกอบ `contextual_text`) โดยยังคง `chunk.text` เป็น Exact Slice 100% เพื่อไม่ให้ทำลายโครงสร้าง Markdown Table/List/Heading
  * **Character Offset Map (Insert / Delete / Replace):** รองรับทั้งการลบ (Delete) และการเติมช่องว่างเมื่อรวมบรรทัดภาษาไทย (Insert/Replace) พร้อมนโยบาย Join ที่ตรวจกับตัวอย่างจริง ~50 จุดตัดบรรทัด *(ต้องมี Property-based Test ด้วย `hypothesis` และ Test กรณีต่อประโยคข้ามหน้า `list[str]`)*
  * **Thread-safety:** แยก Instance ของ `PyThaiNLP crfcut` Tagger ต่อ Thread ด้วย `threading.local()` (หรือครอบ Lock) และต้องมี Multi-threaded Test ใน CI
* **Stage 3: Smart Chunk Packer & Budget Splitter**
  * **Hard Invariant & Budget Accounting:** บังคับ Input Validation **`chunk_size >= 128`** และกำหนดให้ `token_count <= chunk_size` เป็น **Hard Invariant 100%** โดยกำหนด `effective_budget = chunk_size - header_tokens` และสำหรับตาราง/ลิสต์กำหนดงบเนื้อหาจริงคือ **`content_budget = chunk_size - header_tokens - block_prefix_tokens`** (`block_prefix_tokens` คือ Token ของ Table Header + Separator หรือ List Stem) แล้วจึงตัดแบ่งแถวตาราง/ข้อย่อยลิสต์/Prose ในขั้นตอนนี้; หาก `content_budget < min_content_tokens` (`min_content_tokens = max(64, int(chunk_size * 0.25))`) ให้ตัดทอน `heading_path` จากชั้นบนสุดทีละชั้นจนถึง `[]` ก่อน และหากยังไม่พอให้ใช้ *Fallback:* ลดระดับตารางเป็น Plain Prose โดยตัดแบ่งตาม **Row Boundary (`\n`)** แทนการส่งเข้า `PyThaiNLP crfcut` (เพื่อไม่ให้ตัดผ่ากลางคอลัมน์ `|`) หรือไม่แทรก List Stem พร้อมบันทึก Warning อย่างเดียว
  * **Bounded Overlap:** Overlap (`chunk_overlap` / `max_overlap_tokens`, Default = `25%` ของ `chunk_size`) **ใช้เฉพาะกับ `block_type == "prose"`** (ไม่ทำ Overlap บน `table`/`list`) และ **นับรวมอยู่ในงบ `effective_budget`** เพื่อให้ `token_count <= chunk_size` เป็นจริงเสมอ
  * **Offline / Air-gapped Tokenizer:** Default (`tokenizer="default"` หรือ `None`) ใช้ **Thai-calibrated character/grapheme ratio heuristic** (`ceil(len(text) / 2.5)` สำหรับอักขระไทย และ word-based สำหรับอังกฤษ — *เป็นค่าประมาณ (Approximate)*; หากต้องการ Exact Token Budget ใน Production ให้ส่ง Local Path ของ `BAAI/bge-m3` `tokenizer.json` ผ่านไลบรารี `tokenizers` โดยตรง ไม่บังคับ `transformers`/`torch` ใน v0.1) และต้องตรวจสอบว่า `PyThaiNLP crfcut` ทำงาน Offline ได้ครบในเวอร์ชันที่ pin

---

## 3. API Contract, Output Schema & LangChain Adapter

### 3.1 Python API (`duckerchunk`)
```python
from duckerchunk import ClauseChunker
from duckerchunk.adapters.langchain import DuckerLangChainSplitter

chunker = ClauseChunker(
    chunk_size=384,               # ต้อง >= 128
    chunk_overlap=1,
    max_overlap_tokens=96,        # Default 25% ของ chunk_size (ใช้เฉพาะ prose)
    inject_headers=True,
    tokenizer="default",          # Offline Fallback; หรือส่ง path ของ bge-m3 tokenizer.json
    profile="rule",               # Default v0.1 (Zero-ML); "onnx-int8" เป็น Optional Plug-in ใน v0.2
)

# รองรับทั้ง str (ข้อความก้อนเดียว) และ list[str] (1 element = 1 หน้า)
chunks = chunker.chunk(pages_or_text)

# LangChain Integration (include_raw_text: bool = False เป็น Default เพื่อกัน Payload บวม 2 เท่า)
lc_splitter = DuckerLangChainSplitter(chunker=chunker, include_raw_text=False)
docs_from_str = lc_splitter.create_documents([markdown_text], metadatas=[{"source": "doc.md"}])
docs_from_pages = lc_splitter.split_pages(pages_list, metadata={"source": "doc.pdf"})
```

### 3.2 Output Schema (`Chunk`)
* `text`: `raw_text[start_char:end_char]` (**Raw Slice 100%** — ยอมรับได้ว่าหาก Chunk ข้ามหน้าจะมี Footer/เลขหน้าดิบติดอยู่ใน `text` เพื่อให้ Citation Highlighting ตรงต้นฉบับ; กรณี `list[str]` ให้อ้างอิง `raw_text = "\n".join(pages)`)
* `contextual_text`: `header + normalized(span)` (ข้อความที่ผ่าน Stage 0 และซ่อม Fake `\n` แล้ว + แปะ Header / Table Header + Separator / List Stem)
* `token_count`: นับจาก `contextual_text` ด้วย Tokenizer ที่กำหนด
* *Verification:* ต้องมี Unit Test + **Offset-Mapping Test** + **Property-based Test (`hypothesis`)** ยืนยัน `raw_text[start_char:end_char] == chunk.text` ครอบคลุมทุก `block_type` และยืนยันว่า `normalized(span)` กับ `text` ต่างกันเฉพาะจุดที่ Normalizer แตะ
* `heading_path`: `list[str]` ของหัวข้อแม่ (บันทึกอัตราที่ `heading_path` ว่างเป็น Metric ติดตาม)
* `page_range`: `tuple[int, int] | None` แบบ **1-indexed** (`[1, 1]` = หน้าแรก, `[3, 4]` = ข้ามหน้า, Input `str` = `null`)
* `boundary_type`: `"RULE"` ใน v0.1 (`profile="rule"`)
* **ข้อกำหนด Production:** Deterministic, CPU-only, Offline (`pip install` ใช้ได้ทันที), **Zero-Crash Policy** (Input ว่าง/บรรทัดยาวผิดปกติ/ขนาดเอกสารสูงสุด), Thread-safe (`threading.local` + Multi-threaded CI Test), Semantic Versioning, CI บน Python 3.10–3.12

```json
[
  {
    "chunk_id": 0,
    "text": "หากผู้เช่าไม่ชำระค่าเช่าภายในกำหนด 30 วัน นับแต่วันครบกำหนด ให้ถือว่าสัญญาสิ้นสุดลงทันที",
    "contextual_text": "[สัญญาเช่า > การเลิกสัญญา] หากผู้เช่าไม่ชำระค่าเช่าภายในกำหนด 30 วัน นับแต่วันครบกำหนด ให้ถือว่าสัญญาสิ้นสุดลงทันที",
    "token_count": 38,
    "block_type": "prose",
    "heading_path": ["สัญญาเช่า", "การเลิกสัญญา"],
    "page_range": [3, 3],
    "start_char": 120,
    "end_char": 208,
    "boundary_type": "RULE"
  }
]
```

### 3.3 Adapters
* **LangChain Adapter (`DuckerLangChainSplitter` — Must):**
  * พารามิเตอร์ `include_raw_text: bool = False` (ค่าเริ่มต้นเก็บเฉพาะ `start_char` / `end_char` ไม่ยัด `raw_text` ลง `Document.metadata` เพื่อกัน Payload บวม 2 เท่า)
  * `create_documents(texts: list[str], metadatas: list[dict] | None = None) -> list[Document]`: ตรงตามมาตรฐาน LangChain (`page_range = None`) พร้อมใช้กฎ Merge Metadata ห้ามทับ System Keys แบบเดียวกับ `split_pages()`
  * `split_pages(pages: list[str], metadata: dict | None = None) -> list[Document]`: สำหรับเอกสารรายหน้า (`list[str]`) โดย Merge `metadata` ระดับเอกสาร (`source`, `doc_id`) เข้ากับ Chunk Metadata และ **ห้ามทับ System Keys** (`start_char`, `end_char`, `page_range`, `block_type`, `token_count`, `heading_path`)
  * `Document.page_content` = `chunk.contextual_text`
  * `Document.metadata` = `{"start_char": chunk.start_char, "end_char": chunk.end_char, "heading_path": chunk.heading_path, "page_range": chunk.page_range, "block_type": chunk.block_type, "token_count": chunk.token_count}` (+ `"raw_text": chunk.text` เมื่อ `include_raw_text=True`)

---

## 4. Baselines มาตรฐานการประเมินผล และ Gate G1

### 4.1 Baselines (v0.1)
* *ข้อกำหนดร่วม:* ทุก Baseline ในรอบ Eval ต้องใช้ **Tokenizer ของ Embedder ที่ใช้วัด (`intfloat/multilingual-e5-small`)** ตัวเดียวกันทั้งหมด เพื่อไม่ให้ข้อความเกิน 512 tokens แล้วโดนตัดหางเงียบๆ
1. **Token-matched `RecursiveCharacterTextSplitter`:** ปรับให้ใช้ Token Budget ด้วย Tokenizer ตัวเดียวกันและรายงาน `mean / p95 token length` + Chunk Count ต่อเอกสาร
2. **`PyThaiNLP Sentence Packer` (ไม่มี Stage 0/1):** ใช้ทำ Ablation พิสูจน์คุณค่าของ Stage 0 Normalizer และ Stage 1 Guardrail

### 4.2 ชุดประเมินผล (v0.1)
1. **`WangchanX-Legal-ThaiCCL-RAG` (MIT License):** Long Document Assembly (แยกรายงานระดับมาตรา ไม่ปนกับ `iapp_wiki`) — **ใช้เป็นชุดตัดสิน Fragmentation Rate หลักใน Gate G1 โดยวัดทั้ง Clean และ Noise-injected** (ฉีด Noise จาก Noise Catalog ของ Parser จริง)
2. **`iapp_wiki_qa_squad` (OOD Stress Test):** Long Document Assembly — **เน้นวัดที่ Downstream RAG Recall@5** (ส่วน Exact `answer_span` Integrity ให้รายงานเป็น Diagnostic เสริมเท่านั้น เนื่องจากคำตอบสั้น 1–3 คำเกิด Ceiling Effect)
3. **Synthetic Noise Eval:** Unseen Split ของ `WangchanX-Legal-ThaiCCL-RAG` และ `iapp_wiki_qa_squad` ที่ฉีด Noise ด้วย Fixed Seed จาก **Noise Catalog** ของ Parser จริง (มีทั้ง Q&A และมาตราอ้างอิงสำหรับวัด Recall@5 และ Fragmentation Rate)
4. **Business Impact Set (Demo / ทิศทาง):** ไฟล์ PDF จริง 5–8 ฉบับ ที่รันครบทาง `PDF → PyMuPDF4LLM/Docling → duckerchunk` + คำถาม 30–50 ข้อ (แบ่งเป็นชุดจูน 2–3 ฉบับ กับชุดทดสอบที่ไม่แตะ พร้อมติดป้าย Ground-Truth บรรทัด Header/Footer หรือตรวจ False-Removal/Missed-Header เพื่อกัน Normalizer Overfit — ไม่ใช้ตัดสินสถิติ G1)

> *งานวิจัยอ้างอิงที่ยืนยันแล้ว:* Qu et al. (*Findings of NAACL 2025*), Anthropic (*Contextual Retrieval, 2024*), Chroma (*Evaluating Chunking, 2024*)

### 4.3 เมทริกซ์ Gate G1 (v0.1 Zero-ML) และ CPU SLA
* **Gate G1 (ต้องผ่านครบทุกข้อ):**
  1. **Fragmentation Rate:** ชนะทั้ง `Token-matched Recursive` และ `PyThaiNLP Sentence Packer` (**Upper CI ของ $\Delta$ Fragmentation $< 0$** บน `WangchanX-Legal-ThaiCCL-RAG` ทั้งชุด Clean และ Noise-injected, Chunk Size เท่ากัน, Document-level Bootstrap)
  2. **Downstream RAG Recall@5:** วัดด้วย `intfloat/multilingual-e5-small` (Prefix `"query: "` / `"passage: "`) บนชุด Clean และ Noisy เทียบกับทั้ง `Token-matched Recursive` และ `PyThaiNLP Sentence Packer` โดย **Lower CI ของ $\Delta \text{Recall@5} \ge -0.02$** พร้อมรายงาน Coverage แยก
  3. **Citation Exactness:** `chunk.text == raw_text[start_char:end_char]` **100%**
  4. **Table / List Integrity:** **$\ge 99\%$** บนชุดทดสอบสังเคราะห์ **และบังคับรายงานตัวเลขเดียวกันบน Business Impact Set (ชุดทดสอบ PDF จริงที่ไม่แตะ) คู่กันทุกครั้ง**
  5. **Normalizer Precision / Recall:** **Precision $\ge 0.95$** และ **Recall $\ge 0.85$** บนหน้าสังเคราะห์ที่ฉีด Header/Footer **และรายงาน False-Removal / Missed-Header Inspection บน Business Impact Set (ชุดทดสอบ PDF จริงที่ไม่แตะ) คู่กันทุกครั้ง**
* **CPU SLA (v0.1 `profile="rule"`):** รายงาน Throughput (`tokens/sec`), End-to-End Latency ต่อเอกสาร (1k / 10k / 50k tokens) แบบ `p50 / p95` และ Peak RSS บน Hardware อ้างอิง

---

## 5. ขอบเขต v0.1 / v1.0 โครงสร้างโฟลเดอร์ และ Failure Mode Catalog

### 5.1 การจัดลำดับความสำคัญ
| ระดับความสำคัญ | รายการ (Features / Tasks) |
| :--- | :--- |
| **Must-Have (v0.1)** | Stage 0 (Header/Footer Normalizer + Offset Map), Stage 1 (Table + Giant List + Headings), Fake `\n` Repair + Rule-based Boundary (`crfcut` + `threading.local` + Connective Rules), Stage 3 (`effective_budget` + Hard Floor, `max_overlap_tokens`, Offline Heuristic Tokenizer + `tokenizers`), Schema (`page_range`, `heading_path`, `boundary_type="RULE"`), `DuckerLangChainSplitter` (`create_documents`, `split_pages`, `include_raw_text=False`), Eval Harness + Gate G1 + Business Impact Set |
| **Should-Have (v1.0)** | HF Spaces Interactive Demo, `README.md` Before/After, กฎ Regex เติม `heading_path` สำหรับหัวข้อเอกสารไทยที่ไม่มี `#` (`หมวด`, `ส่วนที่`, `ข้อ`, `มาตรา`) |
| **Defer** | Stage 2 Neural (v0.2 ตามเงื่อนไขใน [RFC-v0.2-neural.md](docs/RFC-v0.2-neural.md)), LlamaIndex Adapter, Round-trip PDF |

### 5.2 โครงสร้างโฟลเดอร์ (Directory Blueprint)
```text
Thai-RAG-Clause-Chunker/
├── PRD.md
├── README.md
├── app.py                          # Hugging Face Spaces Interactive Demo (v1.0)
├── pyproject.toml
├── docs/
│   └── RFC-v0.2-neural.md          # สเปกฝั่ง Neural (v0.2)
├── src/
│   └── duckerchunk/
│       ├── __init__.py
│       ├── normalizer.py           # Stage 0: Header/Footer Normalizer & Offset Map
│       ├── guardrail.py            # Stage 1: Table, Giant List, Headings
│       ├── boundary.py             # Fake \n Repair + Rule-based Boundary (threading.local)
│       ├── packer.py               # Stage 3: Smart Packer, Budget & Overlap
│       ├── chunker.py              # Main ClauseChunker Orchestrator & Schema
│       └── adapters/
│           ├── __init__.py
│           └── langchain.py        # DuckerLangChainSplitter (create_documents + split_pages)
├── scripts/
│   └── evaluate.py                 # RAG Recall@5/MRR@5, Fragmentation Rate, Bootstrap CI
└── tests/
    ├── test_normalizer.py          # Property-based Test (hypothesis) + Cross-page list[str]
    ├── test_guardrail.py
    ├── test_packer.py
    ├── test_chunker.py             # Citation Exactness + Multi-threaded Test
    └── test_langchain_adapter.py
```

### 5.3 Failure Mode Catalog (v0.1)
1. **FM-01: Long Clause Exceeding `effective_budget`** $\to$ Fallback ตัดที่ขอบเขตย่อยภายในงบ Token แทนการตัดกลางคำ
2. **FM-03: Malformed PDF Tables (Space-aligned)** $\to$ ระบุเป็น Known Limitation แนะนำให้ใช้ `Docling` / `PyMuPDF4LLM`
3. **FM-06: Chunk-size Confound** $\to$ บังคับใช้ Matched Chunk Size (`mean/p95 tokens`) และรายงาน Chunk Count ต่อเอกสาร
4. **FM-08: Normalizer ลบเนื้อหาจริงผิดพลาด** $\to$ ลบเฉพาะบรรทัดซ้ำข้ามหน้าเกินสัดส่วน + ข้ามเฉพาะโครงสร้างตาราง (`|`) และลิสต์ (ลบ Heading/Bold ขอบบน-ล่างที่ซ้ำข้ามหน้าได้) + Flag ปิดได้ + Offset-Map Test
5. **FM-11: Header ว่างเกือบทั้งหมดใน PDF ไทย** $\to$ บันทึกอัตราที่ `heading_path` ว่างเป็น Metric ติดตาม และเพิ่ม Regex หัวข้อไทยใน v1.0
6. **FM-12: แถวตารางเดี่ยวหรือข้อย่อยลิสต์เดี่ยวเกิน `content_budget`** $\to$ Fallback ตัดภายในแถว/ข้อย่อยนั้นๆ **ภายใต้งบ `content_budget` ที่หัก `block_prefix_tokens` แล้วเสมอ** โดยคง Table Header + Separator หรือ List Stem ใน `contextual_text`
7. **FM-13: ตาราง/ลิสต์ที่ยาวข้ามหน้า (`list[str]`)** $\to$ ระบุเป็น **Known Limitation ใน v0.1** (ตารางหรือลิสต์ที่ถูกตัดข้ามหน้าอาจแยกเป็นคนละบล็อกหากมีบรรทัดคั่นหรือหัวตารางซ้ำ)
8. **Clean Install Dependency (`python-crfsuite`):** ทดสอบ Clean Install บน Python 3.10–3.12 ใน CI และเตรียม **Pure-Python Connective Fallback** กรณี `python-crfsuite` ติดตั้งไม่ได้
9. **FM-14: Fenced Code Blocks (` ``` `) ที่มี `# comment` ภายใน** $\to$ ระบุเป็น **Known Limitation ใน v0.1** (บรรทัด `# comment` ภายใน Code Block อาจถูก Stage 1 อ่านเป็น Markdown Heading)

---

## Changelog (v1.8.6)
1. **Stage 3 Input Validation (2.1, 3.1):** ปรับ **`chunk_size >= 128`** (คง `min_content_tokens = max(64, int(chunk_size * 0.25))`) เพื่อไม่ให้ `content_budget < min_content_tokens` เสมอที่ขอบล่าง
2. **Stage 1 vs Stage 3 Separation (1.2, 2, 2.1):** แยกหน้าที่ **Stage 1 = Block Detection** (ยังไม่ตัดแบ่งตามงบ), **Stage 2A = Fake `\n` Repair + Boundary Split**, และ **Stage 3 = Budget Splitting & Packing**
3. **Synthetic Noise Eval (4.2):** นิยามชัดเจนว่าเป็น Unseen Split ของ `WangchanX-Legal` และ `iapp_wiki` ที่ฉีด Noise จาก Noise Catalog ของ Parser จริง

## Changelog (v1.8.5)
1. **Stage 3 & FM-12 (2.1, 5.3):** หัก `block_prefix_tokens` (Table Header + Separator หรือ List Stem) ออกจากงบเนื้อหาจริง (`content_budget = chunk_size - header_tokens - block_prefix_tokens`) เพื่อรักษา Hard Invariant `token_count <= chunk_size` 100%
2. **Gate G1 ข้อ 5 (4.2–4.3):** กำหนดให้วัด Normalizer `Precision >= 0.95 / Recall >= 0.85` บนหน้าสังเคราะห์ และรายงาน **False-Removal / Missed-Header Inspection** บน Business Impact Set (ชุด PDF จริงที่ไม่แตะ) คู่กัน

## Changelog (v1.8.4)
1. **Stage 3 (2.1):** แก้สูตร `effective_budget = chunk_size - header_tokens` เสมอ (หากไม่พอให้ตัดทอน `heading_path` จนถึง `[]` เพื่อรักษา Hard Invariant `token_count <= chunk_size`) และระบุ Fallback ตารางที่ลดระดับเป็น Plain Prose ให้ตัดตาม **Row Boundary (`\n`)** แทน `PyThaiNLP crfcut`
2. **Eval & Gate G1 (4.2–4.3):** ระบุให้ `WangchanX-Legal-ThaiCCL-RAG` วัดทั้ง **Clean และ Noise-injected** (จาก Noise Catalog ของ Parser จริง)

## Changelog (v1.8.3)
1. **Stage 0 & Stage 2A (2, 2.1):** เพิ่ม Minimum Page Guard (`len(pages) >= 3`) ใน Stage 0 และอนุญาตให้ซ่อม Fake `\n` ทั้งใน Plain Prose และ Continuation Lines ภายในข้อย่อยของ Giant List
2. **Stage 3 & Hard Invariant (2.1, 3.1):** บังคับ `chunk_size >= 64`, ห้ามตัดทอนหัวตาราง (ให้ลดระดับเป็น Plain Prose + Warning แทน), และระบุ Overlap ใช้เฉพาะ `block_type == "prose"` โดยนับรวมใน `effective_budget`
3. **LangChain Adapter (3.1, 3.3):** อัปเดต `create_documents(texts, metadatas=None)` ให้ตรงมาตรฐาน LangChain และย้าย Adapter อื่นๆ ไปไว้เฉพาะใน Defer (5.1)
4. **Eval & Gate G1 (4.1–4.3):** ล็อกทุก Baseline ใช้ Tokenizer ของ `e5-small` ตัวเดียวกัน, ให้ `WangchanX-Legal` ตัดสิน Fragmentation Rate หลัก และ `iapp_wiki` เน้นวัด Downstream RAG Recall@5 (Exact `answer_span` เป็น Diagnostic เสริม)
5. **FM-14 & Housekeeping (5.3):** เพิ่ม **FM-14** (Fenced Code Blocks ที่มี `# comment`) และลบ Changelog เก่า (v1.8.1, v1.8.2) ออก
