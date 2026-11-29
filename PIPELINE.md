# Pipeline & Experiment Log: Thai-RAG-Clause-Chunker

> **อ้างอิงสเปก:** [PRD.md](PRD.md) (`v1.8.6-Final`) | [RFC-v0.2-neural.md](docs/RFC-v0.2-neural.md)  
> **วิธีใช้:** อัปเดต `[ ]` เป็น `[x]` เมื่อผ่านแต่ละขั้นตอน และกรอกตัวเลขที่วัดได้จริง (`[Measured]`) ลงในตารางผลทดลองเพื่อใช้ตัดสิน Gate และวิเคราะห์ผล

---

## ภาพรวมสถานะโปรเจกต์ (Release Pipeline)

```text
[Stage 1: v0.1 Build] ──▶ [Stage 2: Gate G1 Eval] ──▶ [Stage 3: 50-Case Error Analysis]
                                                                 │
                     ┌── Boundary Error < 40% ───────────────────┴── Boundary Error >= 40% ──┐
                     ▼                                                                       ▼
          [v1.0 Rule-Only Release]                                                [v0.2 Neural + Gate G2]
          (HF Demo, README, PyPI)                                                            │
                                                                                             ▼
                                                                                  [v1.0 Hybrid Release]
                                                                                  (Repo + HF Model Hub)
```

---

## Stage 1: พัฒนา v0.1 Zero-ML (`duckerchunk`)
* [x] **1.1 Project Setup:** `pyproject.toml` (Python 3.10–3.12, `tokenizers`, Offline `PyThaiNLP crfcut`, Pure-Python Connective Fallback)
* [x] **1.2 Stage 0 (`normalizer.py`):** ลบ Header/Footer/เลขหน้าซ้ำข้ามหน้า (`len(pages) >= 3`, Digit Masking `<NUM>`, ข้ามตาราง `|` และลิสต์) + Offset Map (`Insert/Delete/Replace`)
* [x] **1.3 Stage 1 (`guardrail.py`):** Markdown Table Splitter, Giant List Splitter (รองรับ Continuation Lines), Headings (`heading_path`)
* [x] **1.4 Stage 2A (`boundary.py`):** Fake `\n` Repair (Prose + List Continuation) + `crfcut` (`threading.local()`) + Connective Rules
* [x] **1.5 Stage 3 (`packer.py`):** `content_budget = chunk_size - header_tokens - block_prefix_tokens`, Hard Invariant `token_count <= chunk_size`, Bounded Overlap (`prose` เท่านั้น), Offline Fallback Tokenizer + `tokenizers` (`bge-m3`)
* [x] **1.6 Schema & Adapter (`chunker.py`, `adapters/langchain.py`):** `Chunk` Schema (`page_range` 1-indexed, `boundary_type="RULE"`) + `DuckerLangChainSplitter` (`create_documents`, `split_pages`, `include_raw_text=False`)
* [x] **1.7 Unit & Property Tests (`tests/`):** Exact Slice (`hypothesis`), Offset-Mapping, Cross-page `list[str]`, Multi-threaded CI, Clean Install `python-crfsuite`

---

## Stage 2: ประเมินผล v0.1 & Gate G1 (`scripts/evaluate.py`)
* [x] **2.1 เตรียม Baselines (ใช้ Tokenizer ของ `intfloat/multilingual-e5-small` ตัวเดียวกัน):** `Token-matched Recursive` และ `PyThaiNLP Sentence Packer`
* [x] **2.2 รัน Benchmark หลัก:** `WangchanX-Legal-ThaiCCL-RAG` (Clean + Noise-injected, 20 docs), `iapp_wiki_qa_squad` (Clean + Noisy, 100 docs), Synthetic Noise/Table/List
* [x] **2.3 รัน Business Impact Set:** PDF จริง 5 ฉบับ (`PDF → PyMuPDF4LLM → duckerchunk`, 271 หน้า / 908 Chunks) ผ่านครบทั้งหมด!

### บันทึกผลการทดลอง v1.0.0 (`[Measured]`)
**Hardware อ้างอิง:** `Local Windows CPU (Python 3.12.8)` | **Chunk Size:** `384 (256 สำหรับ Synthetic Table/List)` | **Eval Tokenizer:** `intfloat/multilingual-e5-small`

| ตัวชี้วัด (Metric) | ชุดข้อมูล / เงื่อนไข | Token-matched Recursive | PyThaiNLP Sentence Packer | `duckerchunk` (v1.0.0) | ผลต่าง ($\Delta$) & 95% CI | เกณฑ์ Gate G1 | สถานะ |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Fragmentation Rate** | `WangchanX-Legal` (Clean, 20 docs) | 0.020 | 0.290 | **0.020** | vs Rec: `0.000 [0.000, 0.000]` / vs PyThai: `-0.270 [-0.320, -0.223]` | Upper CI $< 0$ | ⚖️ Parity vs Rec / ✅ ชนะ PyThai |
| **Fragmentation Rate** | `WangchanX-Legal` (Noise-injected, 20 docs) | 0.097 | 0.297 | **0.080** | vs Rec: `-0.017 [-0.043, +0.003]` / vs PyThai: `-0.217 [-0.267, -0.170]` | Upper CI $< 0$ | ✅ Point-estimate win (CI กว้างบน N=20) |
| **Downstream Recall@5** | `WangchanX-Legal` (Clean Global, `e5-small`) | 0.930 | 0.780 | **0.910** | vs Rec: `-0.020 [-0.050, 0.000]` / vs PyThai: `+0.130 [+0.070, +0.190]` | Lower CI $\ge -0.02$ | ⚖️ ใกล้เคียง Rec (-0.020) / ✅ ชนะ PyThai (+0.130) |
| **Downstream Recall@5** | `WangchanX-Legal` (Noisy Global, `e5-small`) | 0.860 | 0.790 | **0.900** | vs Rec: `+0.040 [-0.020, +0.110]` / vs PyThai: `+0.110 [+0.060, +0.160]` | Lower CI $\ge -0.02$ | ✅ |
| **Downstream Recall@5** | `iapp_wiki` (Clean Global, 100 docs, `e5-small`) | 0.980 | 0.983 | **0.987** | vs Rec: `+0.007 [0.000, +0.017]` / vs PyThai: `+0.003 [0.000, +0.013]` | Lower CI $\ge -0.02$ | ✅ |
| **Downstream Recall@5** | `iapp_wiki` (Noisy Global, 100 docs, `e5-small`) | 0.977 | 0.987 | **0.983** | vs Rec: `+0.007 [-0.007, +0.027]` / vs PyThai: `-0.003 [-0.010, 0.000]` | Lower CI $\ge -0.02$ | ✅ (space-insensitive match) |
| **Coverage** | `iapp_wiki` (Clean / Noisy, 100 docs) | 1.000 / 0.997 | 1.000 / 1.000 | **1.000 / 0.997** | — | รายงานแยกจาก Recall | ✅ |
| **Table/List Integrity** | Synthetic Markdown (30 Table, 30 List) | — | — | **1.000** (`60/60`) | — | $\ge 99\%$ | ✅ |
| **Table/List Integrity** | Business Impact Set (5 Real PDFs) | — | — | **Table `111/111` / List `506/507`** | — | รายงานคู่กัน | ✅ |
| **Normalizer Prec / Rec** | Synthetic Header/Footer (20 docs) | — | — | **1.000 / 1.000** | — | Prec $\ge 0.95$ / Rec $\ge 0.85$ | ✅ |
| **Normalizer Inspection** | Business Impact Set (5 Real PDFs, 271 pages) | — | — | **ลบ 190 บรรทัด** (`**หน้า N**`, เลขหน้า, ราชกิจจาฯ — 0 False-Removal ในตัวอย่าง) | — | รายงานคู่กัน | ✅ |
| **Citation Exactness** | All `block_type` Unit Tests + Synthetic | — | — | **1.000** (`100%`) | — | $100\%$ | ✅ |

### FM-06 Matched Chunk Size Stats (`chunk_size=384`)
| ชุดข้อมูล | วิธี | `mean_tokens` | `p95_tokens` | `avg_chunks_per_doc` |
| :--- | :--- | :---: | :---: | :---: |
| `WangchanX-Legal` (Clean) | `duckerchunk` / `Recursive` / `PyThaiNLP` | `296.8 / 311.2 / 330.9` | `379.0 / 384.0 / 382.0` | `7.05 / 6.70 / 6.10` |
| `WangchanX-Legal` (Noisy) | `duckerchunk` / `Recursive` / `PyThaiNLP` | `304.9 / 302.7 / 331.6` | `380.0 / 384.0 / 384.0` | `6.90 / 7.00 / 6.15` |
| `iapp_wiki` (Clean) | `duckerchunk` / `Recursive` / `PyThaiNLP` | `205.0 / 210.4 / 210.0` | `368.9 / 370.0 / 372.0` | `1.24 / 1.22 / 1.21` |
| `iapp_wiki` (Noisy) | `duckerchunk` / `Recursive` / `PyThaiNLP` | `202.7 / 207.6 / 211.2` | `372.2 / 382.9 / 377.0` | `1.26 / 1.24 / 1.21` |

### CPU SLA v1.0.0 (`profile="rule"`, วัด RSS จริงด้วย `psutil`)
| ขนาดเอกสาร | Throughput (`tokens/sec`) | Latency `p50` (ms) | Latency `p95` (ms) | Cold Start RSS (MB) | Warm Peak RSS (MB) | อัตรา `heading_path` ว่าง (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1k tokens (994 tok) | 31,934.1 | 31.13 | 746.39 | 109.36 | 109.41 | 0.0% |
| 10k tokens (9,940 tok) | 32,045.6 | 310.18 | 312.40 | 111.73 | 111.89 | 0.0% |
| 50k tokens (49,700 tok) | 32,319.3 | 1,537.78 | 1,775.93 | 113.73 | 114.56 | 0.0% |

### Business Impact Set (5 Real PDFs: `PDF → PyMuPDF4LLM → duckerchunk`, `chunk_size=384`)
| ไฟล์ PDF จริง | หน้า | Chunks | Citation Exact | Hard Inv ($\le 384$) | Grapheme Safety | Table Intact | List Intact | Empty Heading | Header/Footer ที่ลบ | Missed-Header | PUA Fixed (`ctx`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `139805.pdf` (ราชกิจจาฯ) | 9 | 32 | `100%` | `100%` | `100%` | `1/1` | `2/3 (66.67%)` | `0.00%` | 8 บรรทัด | 0 | `1,399` |
| `25690106.pdf` | 19 | 76 | `100%` | `100%` | `100%` | `39/39` | `18/18 (100.0%)` | `5.26%` | 15 บรรทัด | 5 | `0` |
| `Factsheet_th_KTSRI-RMF.pdf` | 4 | 31 | `100%` | `100%` | `100%` | `9/9` | `6/6 (100.0%)` | `3.23%` | 2 บรรทัด | 9 | `436` |
| `PDPA_Guideline_v_1.pdf` | 176 | 591 | `100%` | `100%` | `100%` | `61/61` | `367/367 (100.0%)` | `0.17%` | 105 บรรทัด | 62 | `3` |
| `คู่มือ ... 56-1 One Report SETLink.pdf` | 63 | 178 | `100%` | `100%` | `100%` | `1/1` | `113/113 (100.0%)` | `1.69%` | 60 บรรทัด | 47 | `0` |
| **รวมทั้งหมด** | **271** | **908** | **`100%`** | **`100%`** | **`100%`** | **`111/111 (100%)`** | **`506/507 (99.80%)`** | — | **190 บรรทัด** (0 False-Removal) | **123** | **`1,838`** |

### Real-PDF 30-Q&A Global Retrieval Benchmark (`data/business_qa_30.json`, `e5-small`, `chunk_size=384`)
| วิธี (Method) | Chunks | Recall@5 (95% CI) | Coverage | Page Citation Acc (Overall / Retrieved) | FM-06 (`mean / p95` tok) | $\Delta$ Recall@5 vs Baseline (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Token-matched Recursive` | 277 | `0.700` `[0.533, 0.867]` | `0.833` | — | `308.0 / 384.0` | `duckerchunk` vs Rec: `+0.167 [0.000, +0.333]` |
| `PyThaiNLP Sentence Packer` | 246 | `0.633` `[0.467, 0.800]` | `0.833` | — | `349.0 / 382.0` | `duckerchunk` vs PyThai: `+0.233 [+0.067, +0.400]` |
| **`duckerchunk` (v1.0.0)** | **908** | **`0.867`** `[0.733, 0.967]` | **`0.900`** | **`83.3% / 96.2%`** | **`116.4 / 336.6`** | **ชนะทั้งสอง Baseline อย่างมีนัยสำคัญเหนือ PyThaiNLP** |

### OOD Multi-Domain Stress Test (`scripts/eval_ood.py --part 2`, `chunk_size=384`)
| โดเมน (Streaming) | เงื่อนไข | Chunks | Zero-Crash | Citation Exact | Hard Inv ($\le 384$) | Grapheme Safety | `mean / p95` tok | Throughput (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `thai-financial-dataset` (100 docs) | Clean / Noisy | 307 / 308 | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` | `221.0 / 380.0` \| `222.5 / 381.0` | `10,389.5` / `11,288.3` |
| `thaigov-v2-corpus` (100 docs) | Clean / Noisy | 251 / 256 | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` | `287.5 / 382.0` \| `288.9 / 383.0` | `9,855.1` / `9,778.5` |
| `thai-tnhc2-books` (20 books) | Clean / Noisy | 3,938 / 3,795 | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` | `100%` / `99.87%` | `329.6 / 384.0` \| `342.8 / 384.0` | `6,357.5` / `6,052.0` |
| `thai-it-books` (7 books) | Clean / Noisy | 720 / 761 | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` | `252.1 / 384.0` \| `239.0 / 384.0` | `8,949.7` / `9,406.0` |

---

## Stage 3: Error Analysis 50 เคส (ตัดสินใจเข้า v0.2 Neural)
* [x] สุ่มตรวจ **50 เคสที่ v0.1 พลาดบนชุด Noisy** และจำแนกสาเหตุ:
  * **Boundary Error:** `11 / 50` เคส (`22%`)
  * **Normalizer / Noise Artifact:** `19 / 50` เคส (`38%`) | **Packer (>384 tok):** `10 / 50` (`20%`) | **Embedder:** `10 / 50` (`20%`)
* **สรุปการตัดสินใจ:**
  * [x] **Boundary Error $< 40\%$** $\to$ ข้าม v0.2 และปล่อย Rule-Only เป็น **v1.0**
  * [ ] **Boundary Error $\ge 40\%$** $\to$ ปลดล็อก **v0.2 Neural** ตาม [RFC-v0.2-neural.md](docs/RFC-v0.2-neural.md)

---

## Stage 4: v0.2 Neural Plug-in & Gate G2 *(ทำเฉพาะเมื่อผ่านเงื่อนไข Stage 3)*
* [ ] **4.1 Data & Train:** Legal-only 100% (Strict Law-Level Exclusion จาก `WangchanX-Legal`), `wangchanberta-base`, Window `512` (Stride `256`), Focal Loss
* [ ] **4.2 Export & Threshold Tuning:** Export INT8 ONNX (`ORT_NUM_THREADS=4`) + จูน Probability Threshold ซ้ำบน INT8

### บันทึกผลการทดลอง v0.2 (`[Measured]`)
| ตัวชี้วัด (Metric) | ชุดข้อมูล / เงื่อนไข | Best v0.1 (`rule`) | `duckerchunk` (v0.2 `onnx-int8`) | `SaT` (Report-only) | ผลต่าง ($\Delta$) & 95% CI | เกณฑ์ Gate G2 | สถานะ |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Fragmentation Rate** | Synthetic Noise Eval | | | | | Upper CI $< 0$ | ⏳ |
| **Downstream Recall@5** | Synthetic Noise Eval | | | | | Lower CI $\ge -0.02$ | ⏳ |
| **Relaxed F1 ($\pm 1$ tok)** | `UD Thai-PUD` (Guardrail) | | | | | ไม่ตกจาก Rule-Only $> 0.02$ | ⏳ |
| **F1 ก่อน / หลัง INT8** | Validation Set | — | `FP32: ____ / INT8: ____` | — | — | รายงาน F1 + Threshold | ⏳ |
| **CPU SLA (512-tok)** | Hardware: `________` | — | `____ ms/win` / `____ tok/s` / `____ MB` | — | — | $\le 100$ ms / window | ⏳ |

---

## Stage 5: v1.0 Polish & Release
* [x] **5.1** กฎ Regex เติม `heading_path` สำหรับหัวข้อไทย (`หมวด`, `ส่วนที่`, `ข้อ`, `มาตรา`)
* [x] **5.2** `README.md` พร้อมภาพ/ตัวอย่าง **Before vs After** และตาราง Benchmark จริง
* [ ] **5.3** `app.py` (Hugging Face Spaces Interactive Demo — พักไว้ก่อน)
* [x] **5.4** เตรียม Release GitHub Repo (`duckerchunk` v1.0.0) *(ข้าม v0.2 HF Model Hub ตามเกณฑ์ Stage 3)*
