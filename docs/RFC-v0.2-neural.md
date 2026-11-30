# RFC-v0.2: Neural Boundary Classifier (Optional Plug-in)

**English** | [ภาษาไทย](RFC-v0.2-neural.th.md)

> **Status:** RFC v0.2 (Entry condition: triggered only if Boundary Error is the primary failure mode **$\ge 40\%$** in the 50-case noisy Error Analysis of v0.1; currently **not triggered** at `22%`.)  

---

## 1. Controlled Scope (v0.2)
* **1 Backbone, 1 Window, Legal-only:** Locked to a single backbone **`airesearch/wangchanberta-base-att-spm-uncased`** (**Apache-2.0** from `vistec-AI/thai2transformers`), single window size **`512 tokens` (Stride `256`)**, trained on **100%** Public Domain Thai legal documents (excluding secondary backbones, 3-point learning curves, and mixed-wiki weights).
* **Optional Plug-in:** Activated via `ClauseChunker(profile="onnx-int8")`.

---

## 2. Data Strategy & License
* **Train / Val (Document-level Split 95/5):** **100% Thai statutory & official government documents** (Constitution, Acts, Regulations, Announcements, Orders, Court Decisions) under Thailand Copyright Act B.E. 2537 Section 7 (Public Domain).
* **Strict Law-Level Exclusion:** Strictly exclude all laws/Acts appearing in `WangchanX-Legal-ThaiCCL-RAG` (**MIT**) from Train/Val sets.
* **Anti-Shortcut Noise Injection:**
  * Train uses synthetic noise (Fake `\n`, Space Dropping, Marker Dropout).
  * Eval uses a disjoint noise pattern set from Train.
* **License:** `airesearch/wangchanberta-base-att-spm-uncased` (**Apache-2.0**).

---

## 3. Stage 2 Neural Classifier Architecture
* **3 Output Classes:** `O`, `B-CLAUSE`, `B-SECTION`
* **Training:** Uses **Focal Loss / Class-Weighted Cross-Entropy** to handle extreme class imbalance (96–99% class `O`).
* **Inference (INT8 ONNX Runtime, `ORT_NUM_THREADS=4`):**
  * Sliding Window + Triangular / Gaussian Weighted Blending
  * Grapheme-Safe Snapping (prevents splitting Thai combining marks/vowels)
  * **INT8 Threshold Tuning:** Re-tune probability thresholds on the quantized INT8 model and report F1 before/after quantization.

---

## 4. Evaluation & Gate G2
* **Additional Baseline:** `SaT (sat-3l-sm, MIT)` (threshold-tuned on Val Set) — used as a **Reference Benchmark (Report-only)** on Clean/Noisy splits, not as a Gate G2 pass/fail condition (which compares against the best v0.1 baseline).
* **Regression Guardrail in Gate G2 (`UD Thai-PUD`, CC BY-SA 3.0, Eval-only):** Specify sentence-to-paragraph assembly + seed in `DATA_CARD.md`; report **Relaxed ($\pm 1$ token) Boundary F1**, which must not drop more than **`0.02`** below Rule-Only *(excludes `LST20` and `Pk/WindowDiff`)*.
* **Gate G2 (Single Primary):** On **Synthetic Noise Eval (Unseen split of `WangchanX-Legal` and `iapp_wiki` with Noise Catalog injection)** against the best v0.1 baseline: **Upper CI of $\Delta$ Fragmentation $< 0$** (`Δ = DuckerChunk - Baseline`) and **Lower CI of $\Delta \text{Recall@5} \ge -0.02$**.
* **CPU SLA (v0.2):** $\le 100$ ms per window (`512 tokens`, Stride `256`) with **Document Throughput (`tokens/sec`)** and Peak RSS on reference hardware.

---

## 5. Failure Mode Catalog (v0.2 Neural Specific)
* **FM-02: Window Edge Prediction Noise** $\to$ Use 50% Stride with Triangular/Gaussian Weighted Blending and Grapheme-Safe Snapping.
* **FM-04: Label Circularity** $\to$ Use Downstream RAG and `UD Thai-PUD` as primary metrics; demote Distant Supervision F1 to a training sanity check.
* **FM-05: Annotation-Scheme Mismatch** $\to$ Use Relaxed Boundary F1 ($\pm 1$ token).
* **FM-09: INT8 Probability Shift** $\to$ Re-tune probability thresholds on the INT8 model.
* **FM-10: SentencePiece Token $\to$ Char Offset Drift** $\to$ Verify with Offset-Mapping Tests and Property-based Tests (`hypothesis`).
