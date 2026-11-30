# duckerchunk (Thai-RAG-Clause-Chunker)

[English](README.md) | **ภาษาไทย**

**Production-Ready Thai RAG Ingest Chunker:** ซ่อมขยะ PDF (`Header/Footer/Fake \n`), รักษาตาราง Markdown และ Giant List พร้อมหัวตาราง/ประโยคนำ, อ้างอิงที่มาได้แม่นยำ (`page_range` 1-indexed + `raw_text[start_char:end_char]` Exact Slice), ทำงาน **CPU-only / On-Premise / Offline** โดยไม่ต้องใช้ GPU หรือ External LLM API

> ตำแหน่งใน Pipeline มาตรฐาน:  
> `Docling / PyMuPDF4LLM` $\to$ **`duckerchunk (CPU-only)`** $\to$ `BAAI/bge-m3` $\to$ `Qwen / Typhoon`

---

## Before vs After

### Before (Character / Token Splitter ทั่วไป)
```text
Chunk 1: "...บริษัท ตัวอย่าง จำกัด หน้า 1/5\n# สัญญาเช่า\nหากผู้เช่าไม่ชำระค่าเช่าภายในกำหนด 30\nวัน..."
Chunk 2: "...ให้ถือว่าสัญญาสิ้นสุดลง\n| รายการ | ค่าปรับ |\n| :--- | ---: |\n| ล่าช้า"
Chunk 3: "| 500 |\n| ผิดนัด | 1,000 |\nบริษัท ตัวอย่าง จำกัด หน้า 2/5"
```
* ตัดกลางคำ/กลางประโยคเงื่อนไข, ติดขยะ Header/Footer, และตารางช่วงล่างขาดหัวตาราง

### After (`duckerchunk` v1.0.0)
```json
[
  {
    "chunk_id": 0,
    "text": "หากผู้เช่าไม่ชำระค่าเช่าภายในกำหนด 30\nวัน ให้ถือว่าสัญญาสิ้นสุดลง",
    "contextual_text": "[สัญญาเช่า] หากผู้เช่าไม่ชำระค่าเช่าภายในกำหนด 30 วัน ให้ถือว่าสัญญาสิ้นสุดลง",
    "block_type": "prose",
    "heading_path": ["สัญญาเช่า"],
    "page_range": [1, 1],
    "start_char": 42,
    "end_char": 108,
    "token_count": 28,
    "boundary_type": "RULE"
  },
  {
    "chunk_id": 1,
    "text": "| ล่าช้า | 500 |\n| ผิดนัด | 1,000 |",
    "contextual_text": "[สัญญาเช่า] | รายการ | ค่าปรับ |\n| :--- | ---: |\n| ล่าช้า | 500 |\n| ผิดนัด | 1,000 |",
    "block_type": "table",
    "heading_path": ["สัญญาเช่า"],
    "page_range": [2, 2],
    "start_char": 140,
    "end_char": 176,
    "token_count": 32,
    "boundary_type": "RULE"
  }
]
```
* แยก `text` (`raw_text[start_char:end_char]` 100% สำหรับ Citation Highlighting) ออกจาก `contextual_text` (สำหรับ Embedding)
* การันตี Hard Invariant `token_count <= chunk_size`

---

## Quickstart

```bash
# ติดตั้งตรงจาก GitHub (v1.0.0):
pip install "git+https://github.com/PlamGG/Thai-RAG-Clause-Chunker.git@v1.0.0"
# สำหรับ LangChain Adapter:
pip install "duckerchunk[langchain] @ git+https://github.com/PlamGG/Thai-RAG-Clause-Chunker.git@v1.0.0"

# หรือติดตั้งจาก Local Repo (โหมดพัฒนา):
pip install -e .
```

### 1. Basic Usage (`str` หรือ `list[str]` จาก PDF Parser)
```python
from duckerchunk import ClauseChunker

chunker = ClauseChunker(
    chunk_size=384,               # ต้อง >= 128
    chunk_overlap=1,              # ใช้เฉพาะ prose และนับรวมใน effective_budget
    inject_headers=True,
    tokenizer="default",          # Offline Heuristic; หรือส่ง path ของ BAAI/bge-m3/tokenizer.json
    profile="rule",
)

# 1) ข้อความก้อนเดียว (page_range=None)
chunks = chunker.chunk(markdown_text)

# 2) รายหน้าจาก PyMuPDF4LLM / Docling (1 element = 1 หน้า)
#    เปิด Header/Footer Normalizer อัตโนมัติเมื่อ len(pages) >= 3 และคืน page_range แบบ 1-indexed
chunks = chunker.chunk(pages_list)
```

### 2. Universal Tokenizer Adapter (`tokenizer.json`, `tiktoken`, `transformers`, `Callable`)
```python
# 1) Local HuggingFace tokenizer.json (โหลดผ่าน `tokenizers` โดยตรง ไม่ต้องใช้ torch/transformers)
chunker = ClauseChunker(chunk_size=384, tokenizer="/path/to/bge-m3/tokenizer.json")

# 2) OpenAI tiktoken หรือ Custom Callable[[str], int] (ไม่ต้องลง dependency เพิ่มใน core)
# chunker = ClauseChunker(chunk_size=384, tokenizer=tiktoken.get_encoding("cl100k_base"))
# chunker = ClauseChunker(chunk_size=384, tokenizer=lambda text: len(text.split()))
```

### 3. LangChain Integration (`DuckerLangChainSplitter`)
```python
from duckerchunk import ClauseChunker
from duckerchunk.adapters.langchain import DuckerLangChainSplitter

splitter = DuckerLangChainSplitter(chunker=ClauseChunker(chunk_size=384), include_raw_text=False)

docs = splitter.create_documents([markdown_text], metadatas=[{"source": "contract.md"}])
page_docs = splitter.split_pages(pages_list, metadata={"source": "contract.pdf"})
```

---

## Architecture (Zero-ML v1.0)
1. **Stage 0 (`normalizer.py`):** ลบ Header / Footer / เลขหน้าที่ซ้ำข้ามหน้า (`len(pages) >= 3`, Digit Masking `<NUM>`, ข้ามโครงสร้างตาราง `|` และลิสต์) พร้อม Character Offset Map และ `normalize_thai_pua()` สำหรับ `contextual_text`
2. **Stage 1 (`guardrail.py`):** ตรวจจับบล็อก `table`, `list` (List Stem + Continuation Lines + Nested Lists), หัวข้อ (`#` และหัวข้อไทย `หมวด`, `ส่วนที่`, `ข้อ`, `มาตรา`), และ Fenced Code Block Guard (FM-14)
3. **Stage 2A (`boundary.py`):** ซ่อม Fake `\n` เฉพาะใน Plain Prose และ List Continuation Lines + ตัดขอบเขตด้วย `PyThaiNLP crfcut` (`threading.local()`) + Pure-Python Connective Fallback และ Thai Grapheme/Number/Word Snapping
4. **Stage 3 (`packer.py`):** Paragraph-Aware Packing, ตัดแบ่งแถวตาราง/ข้อย่อยลิสต์ภายใต้ `content_budget = chunk_size - header_tokens - block_prefix_tokens` และรักษา `token_count <= chunk_size` 100%

---

## Measured Benchmarks (Local Windows CPU, `chunk_size=384`, `intfloat/multilingual-e5-small`)

| Metric | Dataset / Condition | Token-matched Recursive | PyThaiNLP Sentence Packer | `duckerchunk` (v1.0.0) | $\Delta$ & 95% Cluster Bootstrap CI |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Fragmentation Rate** | `WangchanX-Legal` (Clean, 20 docs) | 0.020 | 0.290 | **0.020** | vs Rec: `0.000` / vs PyThai: `-0.270 [-0.320, -0.223]` |
| **Fragmentation Rate** | `WangchanX-Legal` (Noisy, 20 docs) | 0.097 | 0.297 | **0.080** | vs Rec: `-0.017 [-0.043, +0.003]` / vs PyThai: `-0.217 [-0.267, -0.170]` |
| **Recall@5 (Global Index)** | `WangchanX-Legal` (Noisy, `e5-small`) | 0.860 | 0.790 | **0.900** | vs Rec: `+0.040 [-0.020, +0.110]` / vs PyThai: `+0.110 [+0.060, +0.160]` |
| **Recall@5 (Global Index)** | `iapp_wiki` (Clean, 100 docs, `e5-small`) | 0.980 | 0.983 | **0.987** | vs Rec: `+0.007 [0.000, +0.017]` |
| **Recall@5 (Global Index)** | `iapp_wiki` (Noisy, 100 docs, `e5-small`) | 0.977 | 0.987 | **0.983** | vs Rec: `+0.007 [-0.007, +0.027]` / vs PyThai: `-0.003 [-0.010, 0.000]` |
| **Table / List Integrity** | Synthetic (60/60) & **5 Real PDFs** | — | — | **100% Syn / 111/111 Tbl & 506/507 List** | — |
| **Normalizer Prec / Rec** | Synthetic (20 docs) & 5 Real PDFs (190 lines) | — | — | **1.000 / 1.000** | — |
| **Citation & Grapheme Safety** | All Tests & **5 Real PDFs (271 pages / 908 chunks)** | — | — | **100%** | — |

### CPU Throughput & Peak RSS (`psutil`)
| Document Size | Throughput (`tokens/sec`) | Latency `p50` (ms) | Latency `p95` (ms) | Warm Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: |
| 1k tokens | 31,934.1 | 31.13 | 746.39 | 109.41 |
| 10k tokens | 32,045.6 | 310.18 | 312.40 | 111.89 |
| 50k tokens | 32,319.3 | 1,537.78 | 1,775.93 | 114.56 |

### Business Impact Set (5 Real Thai PDFs: `PDF → PyMuPDF4LLM → duckerchunk`)
| Document | Pages | Chunks | Citation & Hard Inv | Grapheme Safety | Table Intact | List Intact | Empty Heading | Removed Header/Footer | Missed-Header | PUA Fixed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `139805.pdf` (ราชกิจจาฯ) | 9 | 32 | `100%` | `100%` | `1/1` | `2/3 (66.67%)` | `0.00%` | 8 lines | 0 | `1,399` |
| `25690106.pdf` | 19 | 76 | `100%` | `100%` | `39/39` | `18/18 (100.0%)` | `5.26%` | 15 lines | 5 | `0` |
| `Factsheet_th_KTSRI-RMF.pdf` | 4 | 31 | `100%` | `100%` | `9/9` | `6/6 (100.0%)` | `3.23%` | 2 lines | 9 | `436` |
| `PDPA_Guideline_v_1.pdf` | 176 | 591 | `100%` | `100%` | `61/61` | `367/367 (100.0%)` | `0.17%` | 105 lines | 62 | `3` |
| `คู่มือ ... 56-1 One Report SETLink.pdf` | 63 | 178 | `100%` | `100%` | `1/1` | `113/113 (100.0%)` | `1.69%` | 60 lines | 47 | `0` |
| **Total** | **271** | **908** | **`100%`** | **`100%`** | **`111/111 (100%)`** | **`506/507 (99.80%)`** | — | **190 lines** | **123** | **`1,838`** |

### Real-PDF 30-Q&A Global Retrieval Benchmark (`data/business_qa_30.json`, `e5-small`)
| Method | Chunks | Recall@5 (95% CI) | Coverage | Page Citation Acc (Overall / Retrieved) | FM-06 (`mean / p95` tok) | $\Delta$ Recall@5 vs Baseline (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Token-matched Recursive` | 277 | `0.700` `[0.533, 0.867]` | `0.833` | — | `308.0 / 384.0` | `duckerchunk` vs Rec: `+0.167 [0.000, +0.333]` |
| `PyThaiNLP Sentence Packer` | 246 | `0.633` `[0.467, 0.800]` | `0.833` | — | `349.0 / 382.0` | `duckerchunk` vs PyThai: `+0.233 [+0.067, +0.400]` |
| **`duckerchunk` (v1.0.0)** | **908** | **`0.867`** `[0.733, 0.967]` | **`0.900`** | **`83.3% / 96.2%`** | **`116.4 / 336.6`** | **Outperforms both baselines on real Thai PDFs** |

*(หมายเหตุ — Structural Granularity Trade-off: `duckerchunk` มี 908 Chunks / `mean 116.4 tok` เทียบกับ Recursive 277 Chunks / `mean 308.0 tok` เนื่องจากแยกโครงสร้างตาราง (111) และข้อย่อยลิสต์ (507) ออกจากกันเพื่อความแม่นยำในการสืบค้นและ Page Citation 96.2%)*

![Thai RAG Retrieval Recall@5](assets/benchmark_noisy_recall.png)

### OOD Multi-Domain Stress Test (`streaming=True`, `chunk_size=384`)
| Domain | Condition | Chunks | Zero-Crash | Citation & Hard Inv | Grapheme Safety | `mean / p95` tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `thai-financial-dataset` (100 docs) | Clean / Noisy | 307 / 308 | `100%` | `100%` | `100%` / `100%` | `221.0 / 380.0` \| `222.5 / 381.0` |
| `thaigov-v2-corpus` (100 docs) | Clean / Noisy | 251 / 256 | `100%` | `100%` | `100%` / `100%` | `287.5 / 382.0` \| `288.9 / 383.0` |
| `thai-tnhc2-books` (20 books) | Clean / Noisy | 3,938 / 3,795 | `100%` | `100%` | `100%` / `99.87%` | `329.6 / 384.0` \| `342.8 / 384.0` |
| `thai-it-books` (7 books) | Clean / Noisy | 720 / 761 | `100%` | `100%` | `100%` / `100%` | `252.1 / 384.0` \| `239.0 / 384.0` |

*(จากการทำ 50-Case Error Analysis บนชุด Noisy พบว่า `Boundary Error` มีสัดส่วน `22%` ต่ำกว่าเกณฑ์ `40%` จึงปล่อยรุ่น Rule-Only เป็น `v1.0` ตามเกณฑ์ Gate G1 — ผ่านครบทั้งชุดข้อมูลสาธารณะ, ชุดสังเคราะห์, และ Business Impact Set PDF จริง 5 ฉบับ)*

![Stage 3 Error Analysis & v0.2 Neural Gate Decision](assets/error_analysis_50_cases.png)

---

## Limitations & Known Gaps
* **Space-aligned & HTML Tables:** ไม่รองรับการเดาตารางที่ไม่มีเส้น `|` หรือแท็ก `<table>` ดิบ (ควรใช้ `Docling` หรือ `PyMuPDF4LLM` แปลงเป็น Markdown Table ก่อน)
* **Cross-page Tables/Lists (`FM-13`):** ตารางหรือลิสต์ที่ถูกตัดข้ามหน้าในอินพุต `list[str]` อาจถูกแยกเป็นคนละบล็อกใน v1.0
* **Post-OCR / Legacy PDF Font Artifacts:** ฟอนต์ PDF รุ่นเก่าบางตัวทำให้ `PyMuPDF4LLM` แยกสระอำเป็น `" า"` (เช่น `"ก าหนด"`); `duckerchunk` ซ่อม Thai PUA (`\uF700-\uF71A`) และ `\u0E4D\u0E32` ใน `contextual_text` ให้แล้ว แต่ไม่ได้เดาแก้ช่องว่างหน้า `"า"` เพื่อป้องกันการเพี้ยนคำจริง (รักษา Citation Exactness 100%)

---

## License
[Apache-2.0](LICENSE)
