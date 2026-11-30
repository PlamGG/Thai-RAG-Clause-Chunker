# duckerchunk (Thai-RAG-Clause-Chunker)

**English** | [ภาษาไทย](README.th.md)

**Production-Ready Thai RAG Ingest Chunker:** Repairs PDF noise (`Header/Footer/Fake \n`), preserves Markdown tables and giant/nested lists with repeated headers/stems, guarantees exact source citations (`1-indexed page_range` + `raw_text[start_char:end_char]`), and runs **CPU-only / On-Premise / Offline** with zero GPU or external LLM API dependencies.

> Standard Pipeline Position:  
> `Docling / PyMuPDF4LLM` $\to$ **`duckerchunk (CPU-only)`** $\to$ `BAAI/bge-m3` $\to$ `Qwen / Typhoon`

---

## Before vs After

### Before (Generic Character / Token Splitter)
```text
Chunk 1: "...บริษัท ตัวอย่าง จำกัด หน้า 1/5\n# สัญญาเช่า\nหากผู้เช่าไม่ชำระค่าเช่าภายในกำหนด 30\nวัน..."
Chunk 2: "...ให้ถือว่าสัญญาสิ้นสุดลง\n| รายการ | ค่าปรับ |\n| :--- | ---: |\n| ล่าช้า"
Chunk 3: "| 500 |\n| ผิดนัด | 1,000 |\nบริษัท ตัวอย่าง จำกัด หน้า 2/5"
```
* Splits mid-word/mid-clause, leaks header/footer noise into embeddings, and detaches lower table rows from their headers.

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
* Separates `text` (`raw_text[start_char:end_char]` 100% for citation highlighting) from `contextual_text` (for embedding).
* Guarantees the hard invariant `token_count <= chunk_size`.

---

## Quickstart

```bash
# Install directly from GitHub (v1.0.0):
pip install "git+https://github.com/PlamGG/Thai-RAG-Clause-Chunker.git@v1.0.0"
# With LangChain Adapter:
pip install "duckerchunk[langchain] @ git+https://github.com/PlamGG/Thai-RAG-Clause-Chunker.git@v1.0.0"

# Or install from a local clone (development mode):
pip install -e .
```

### 1. Basic Usage (`str` or `list[str]` from a PDF Parser)
```python
from duckerchunk import ClauseChunker

chunker = ClauseChunker(
    chunk_size=384,               # must be >= 128
    chunk_overlap=1,              # prose only; counted inside effective_budget
    inject_headers=True,
    tokenizer="default",          # offline heuristic; or pass a local tokenizer/callable
    profile="rule",
)

# 1) Single markdown string (page_range=None)
chunks = chunker.chunk(markdown_text)

# 2) Per-page list from PyMuPDF4LLM / Docling (1 element = 1 page)
#    Automatically enables Header/Footer Normalizer when len(pages) >= 3 and returns 1-indexed page_range
chunks = chunker.chunk(pages_list)
```

### 2. Universal Tokenizer Adapter (`tokenizer.json`, `tiktoken`, `transformers`, `Callable`)
```python
# 1) Local HuggingFace tokenizer.json (loaded via `tokenizers`, no torch/transformers required)
chunker = ClauseChunker(chunk_size=384, tokenizer="/path/to/bge-m3/tokenizer.json")

# 2) OpenAI tiktoken or custom Callable[[str], int] (zero extra core dependencies)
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
1. **Stage 0 (`normalizer.py`):** Removes repeated page headers/footers/page numbers (`len(pages) >= 3`, digit masking `<NUM>`, skips `|` tables and lists) while maintaining a reversible character `OffsetMap`, plus `normalize_thai_pua()` for `contextual_text`.
2. **Stage 1 (`guardrail.py`):** Detects `table`, `list` (stem + continuation lines + nested lists), headings (`#` and Thai legal/document headers such as `หมวด`, `ส่วนที่`, `ข้อ`, `มาตรา`), and fenced code blocks (FM-14).
3. **Stage 2A (`boundary.py`):** Repairs fake `\n` inside prose and list continuation lines + splits clauses via `PyThaiNLP crfcut` (`threading.local()`) with Pure-Python fallback and Thai grapheme/number/word snapping.
4. **Stage 3 (`packer.py`):** Paragraph-aware packing, row-wise table splitting, item-wise list splitting under `content_budget = chunk_size - header_tokens - block_prefix_tokens`, strictly enforcing `token_count <= chunk_size`.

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
| `139805.pdf` (Royal Gazette) | 9 | 32 | `100%` | `100%` | `1/1` | `2/3 (66.67%)` | `0.00%` | 8 lines | 0 | `1,399` |
| `25690106.pdf` | 19 | 76 | `100%` | `100%` | `39/39` | `18/18 (100.0%)` | `5.26%` | 15 lines | 5 | `0` |
| `Factsheet_th_KTSRI-RMF.pdf` | 4 | 31 | `100%` | `100%` | `9/9` | `6/6 (100.0%)` | `3.23%` | 2 lines | 9 | `436` |
| `PDPA_Guideline_v_1.pdf` | 176 | 591 | `100%` | `100%` | `61/61` | `367/367 (100.0%)` | `0.17%` | 105 lines | 62 | `3` |
| `56-1 One Report SETLink Manual.pdf` | 63 | 178 | `100%` | `100%` | `1/1` | `113/113 (100.0%)` | `1.69%` | 60 lines | 47 | `0` |
| **Total** | **271** | **908** | **`100%`** | **`100%`** | **`111/111 (100%)`** | **`506/507 (99.80%)`** | — | **190 lines** | **123** | **`1,838`** |

### Real-PDF 30-Q&A Global Retrieval Benchmark (`data/business_qa_30.json`, `e5-small`)
| Method | Chunks | Recall@5 (95% CI) | Coverage | Page Citation Acc (Overall / Retrieved) | FM-06 (`mean / p95` tok) | $\Delta$ Recall@5 vs Baseline (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Token-matched Recursive` | 277 | `0.700` `[0.533, 0.867]` | `0.833` | — | `308.0 / 384.0` | `duckerchunk` vs Rec: `+0.167 [0.000, +0.333]` |
| `PyThaiNLP Sentence Packer` | 246 | `0.633` `[0.467, 0.800]` | `0.833` | — | `349.0 / 382.0` | `duckerchunk` vs PyThai: `+0.233 [+0.067, +0.400]` |
| **`duckerchunk` (v1.0.0)** | **908** | **`0.867`** `[0.733, 0.967]` | **`0.900`** | **`83.3% / 96.2%`** | **`116.4 / 336.6`** | **Outperforms both baselines on real Thai PDFs** |

*(Note — Structural Granularity Trade-off: `duckerchunk` produces 908 chunks / `mean 116.4 tok` vs Recursive's 277 chunks / `mean 308.0 tok` because it isolates 111 tables and 507 list items into dedicated structural blocks for higher retrieval precision and 96.2% Page Citation accuracy.)*

![Thai RAG Retrieval Recall@5](assets/benchmark_noisy_recall.png)

### OOD Multi-Domain Stress Test (`streaming=True`, `chunk_size=384`)
| Domain | Condition | Chunks | Zero-Crash | Citation & Hard Inv | Grapheme Safety | `mean / p95` tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `thai-financial-dataset` (100 docs) | Clean / Noisy | 307 / 308 | `100%` | `100%` | `100%` / `100%` | `221.0 / 380.0` \| `222.5 / 381.0` |
| `thaigov-v2-corpus` (100 docs) | Clean / Noisy | 251 / 256 | `100%` | `100%` | `100%` / `100%` | `287.5 / 382.0` \| `288.9 / 383.0` |
| `thai-tnhc2-books` (20 books) | Clean / Noisy | 3,938 / 3,795 | `100%` | `100%` | `100%` / `99.87%` | `329.6 / 384.0` \| `342.8 / 384.0` |
| `thai-it-books` (7 books) | Clean / Noisy | 720 / 761 | `100%` | `100%` | `100%` / `100%` | `252.1 / 384.0` \| `239.0 / 384.0` |

*(50-Case Error Analysis on noisy inputs showed `Boundary Error` accounted for `22%` — below the `40%` neural gate threshold — so the rule-only architecture was shipped as `v1.0`, passing Gate G1 across public benchmarks, synthetic suites, and 5 real Thai PDFs.)*

![Stage 3 Error Analysis & v0.2 Neural Gate Decision](assets/error_analysis_50_cases.png)

---

## Limitations & Known Gaps
* **Space-aligned & HTML Tables:** Does not infer borderless space-aligned tables or raw `<table>` HTML tags (convert PDFs to Markdown tables first using `Docling` or `PyMuPDF4LLM`).
* **Cross-page Tables/Lists (`FM-13`):** Tables or lists split across page boundaries in `list[str]` input may be treated as separate blocks in v1.0.
* **Post-OCR / Legacy PDF Font Artifacts:** Some legacy Thai PDF fonts cause `PyMuPDF4LLM` to extract Sara Am (`ำ`) with a leading space (`" า"`, e.g., `"ก าหนด"`). `duckerchunk` normalizes Thai PUA (`\uF700-\uF71A`) and `\u0E4D\u0E32` in `contextual_text`, but intentionally avoids heuristic space removal before `"า"` to preserve 100% citation exactness.

---

## License
[Apache-2.0](LICENSE)
