# RFC-v0.2: Neural Boundary Classifier (Optional Plug-in)

[English](RFC-v0.2-neural.md) | **ภาษาไทย**

> **สถานะเอกสาร:** RFC v0.2 (เงื่อนไขเข้า: ทำงานเฉพาะเมื่อ Boundary Error เป็นสาเหตุหลัก **$\ge 40\%$** จาก Error Analysis 50 เคสที่ v0.1 พลาดบนชุด Noisy; ปัจจุบัน **ยังไม่เข้าเกณฑ์** ที่ `22%`)  

---

## 1. ขอบเขต v0.2 (Controlled Scope)
* **1 Backbone, 1 Window, Legal-only:** ล็อก Backbone เดียวคือ **`airesearch/wangchanberta-base-att-spm-uncased`** (**Apache-2.0** จาก `vistec-AI/thai2transformers`), ล็อก Window Size เดียวคือ **`512 tokens` (Stride `256`)**, และเทรนบนข้อมูลกฎหมายไทย Public Domain **100%** (ตัด Backbone ตัวที่สอง, Learning Curve 3 จุด, และ Mixed-Wiki Weights ออก)
* **Optional Plug-in:** เปิดใช้งานผ่าน `ClauseChunker(profile="onnx-int8")`

---

## 2. ยุทธศาสตร์ข้อมูลและ License (Data Strategy & License)
* **Train / Val (Document-level Split 95/5):** **100% ตัวบทกฎหมายไทยและเอกสารราชการ** (รัฐธรรมนูญ กฎหมาย ระเบียบ ประกาศ คำสั่ง คำพิพากษา) ตาม พ.ร.บ. ลิขสิทธิ์ พ.ศ. 2537 มาตรา 7 (Public Domain)
* **Strict Law-Level Exclusion:** บล็อกรายชื่อกฎหมาย/พ.ร.บ. ทั้งหมดที่ปรากฏใน `WangchanX-Legal-ThaiCCL-RAG` (**MIT**) ออกจาก Train/Val Set อย่างเด็ดขาด
* **Anti-Shortcut Noise Injection:**
  * Train ใช้ Synthetic Noise (Fake `\n`, Space Dropping, Marker Dropout)
  * Eval ใช้ Noise Pattern คนละชุดกับ Train
* **License:** `airesearch/wangchanberta-base-att-spm-uncased` (**Apache-2.0**)

---

## 3. สถาปัตยกรรม Stage 2 Neural Classifier
* **3 Output Classes:** `O`, `B-CLAUSE`, `B-SECTION`
* **Training:** ใช้ **Focal Loss / Class-Weighted Cross-Entropy** เพื่อแก้ Extreme Class Imbalance (96–99% คลาส `O`)
* **Inference (INT8 ONNX Runtime, `ORT_NUM_THREADS=4`):**
  * Sliding Window + Triangular / Gaussian Weighted Blending
  * Grapheme-Safe Snapping (กันตัดผ่ากลางสระ/วรรณยุกต์ไทย)
  * **INT8 Threshold Tuning:** ต้องจูน Probability Threshold ซ้ำบนโมเดล INT8 และรายงาน F1 ก่อน/หลัง Quantize

---

## 4. การประเมินผลและ Gate G2
* **Baselines เพิ่มเติม:** `SaT (sat-3l-sm, MIT)` (จูน Threshold บน Val Set) — ใช้เป็น **Reference Benchmark (Report-only)** รายงานเทียบเคียงบน Clean/Noisy เท่านั้น ไม่ได้เป็นเงื่อนไขตัดสิน Gate G2 (ซึ่งเทียบกับ Baseline ที่ดีที่สุดของ v0.1)
* **Regression Guardrail ใน Gate G2 (`UD Thai-PUD`, CC BY-SA 3.0, Eval-only):** ระบุวิธีต่อประโยคเดี่ยวเป็นย่อหน้า + Seed ใน `DATA_CARD.md`; รายงาน **Relaxed ($\pm 1$ token) Boundary F1** โดยต้องไม่ตกจาก Rule-Only เกิน **`0.02`** *(ตัด `LST20` และ `Pk/WindowDiff` ออก)*
* **Gate G2 (Primary เดียว):** บน **Synthetic Noise Eval (Unseen Split ของ `WangchanX-Legal` และ `iapp_wiki` ที่ฉีด Noise จาก Noise Catalog)** เทียบ Baseline ที่ดีที่สุดของ v0.1 ให้ **Upper CI ของ $\Delta$ Fragmentation $< 0$** (`Δ = DuckerChunk - Baseline`) และ **Lower CI ของ $\Delta \text{Recall@5} \ge -0.02$**
* **CPU SLA (v0.2):** $\le 100$ ms ต่อ Window (`512 tokens`, Stride `256`) พร้อม **Document Throughput (`tokens/sec`)** และ Peak RSS บน Hardware อ้างอิง

---

## 5. Failure Mode Catalog (เฉพาะ v0.2 Neural)
* **FM-02: Window Edge Prediction Noise** $\to$ ใช้ Stride 50% ร่วมกับ Triangular/Gaussian Weighted Blending และ Grapheme-Safe Snapping
* **FM-04: Label Circularity** $\to$ ใช้ Downstream RAG และ `UD Thai-PUD` เป็นตัววัดหลัก ลด Distant Supervision F1 เป็น Training Sanity Check
* **FM-05: Annotation-Scheme Mismatch** $\to$ ใช้ Relaxed Boundary F1 ($\pm 1$ token)
* **FM-09: INT8 เลื่อน Probability** $\to$ จูน Probability Threshold ซ้ำบนโมเดล INT8
* **FM-10: Token $\to$ Char Offset จาก SentencePiece เพี้ยน** $\to$ ทดสอบด้วย Offset-Mapping Test และ Property-based Test (`hypothesis`)
