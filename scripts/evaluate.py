"""Gate G1 Evaluation Harness for duckerchunk (v0.1 Zero-ML).

Runs:
1. Synthetic Benchmarks (Table/List Integrity, Normalizer Precision/Recall, Citation Exactness)
2. CPU SLA Benchmarks (1k / 10k / 50k tokens: throughput, p50/p95 latency, peak RSS)
3. WangchanX-Legal-ThaiCCL-RAG (Clean & Noise-injected Fragmentation Rate + 95% Cluster Bootstrap)
4. iapp_wiki_qa_squad (Clean & Noisy Downstream RAG Recall@5 + Coverage with e5-small + 95% CI)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Sequence

import numpy as np
import psutil

from duckerchunk import Chunk, ClauseChunker
from duckerchunk.boundary import split_clauses_with_spans
from duckerchunk.normalizer import normalize_pages
from duckerchunk.packer import TokenCounter

_GRAPHEME_COMBINING_RE = re.compile(r"[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]")


# ---------------------------------------------------------------------------
# Baselines (Token-matched using the same embedder tokenizer)
# ---------------------------------------------------------------------------

def token_matched_recursive_split(
    text: str,
    counter: TokenCounter,
    chunk_size: int = 384,
    overlap_tokens: int = 48,
) -> list[str]:
    """Baseline 1: Recursive character/separator splitter matched to exact token budget."""
    if not text or not text.strip():
        return []

    separators = ["\n\n", "\n", " ", ""]

    def _split_rec(segment: str, sep_idx: int) -> list[str]:
        if counter.count(segment) <= chunk_size:
            return [segment]
        if sep_idx >= len(separators):
            return [segment]

        sep = separators[sep_idx]
        if sep == "":
            # Hard character split respecting Thai combining marks
            out: list[str] = []
            start = 0
            n = len(segment)
            while start < n:
                lo, hi, best = start + 1, n, start + 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    snap = mid
                    while snap < n and _GRAPHEME_COMBINING_RE.match(segment[snap]):
                        snap += 1
                    if counter.count(segment[start:snap]) <= chunk_size:
                        best = snap
                        lo = mid + 1
                    else:
                        hi = mid - 1
                while best < n and _GRAPHEME_COMBINING_RE.match(segment[best]):
                    best += 1
                if best <= start:
                    best = min(n, start + 1)
                out.append(segment[start:best])
                start = best
            return out

        parts = segment.split(sep)
        merged: list[str] = []
        cur = ""
        for p in parts:
            cand = p if not cur else f"{cur}{sep}{p}"
            if counter.count(cand) <= chunk_size:
                cur = cand
            else:
                if cur:
                    merged.append(cur)
                if counter.count(p) <= chunk_size:
                    cur = p
                else:
                    merged.extend(_split_rec(p, sep_idx + 1))
                    cur = ""
        if cur:
            merged.append(cur)
        return merged

    atomic_chunks = _split_rec(text, 0)
    if overlap_tokens <= 0 or len(atomic_chunks) <= 1:
        return [c for c in atomic_chunks if c.strip()]

    # Apply bounded suffix overlap
    overlapped: list[str] = [atomic_chunks[0]]
    for idx in range(1, len(atomic_chunks)):
        prev = atomic_chunks[idx - 1]
        cur = atomic_chunks[idx]
        # Take trailing characters up to overlap_tokens
        tail = prev[-min(len(prev), overlap_tokens * 3):]
        while tail and counter.count(tail + " " + cur) > chunk_size:
            tail = tail[max(1, len(tail) // 4):]
        if tail and counter.count(tail) <= overlap_tokens:
            overlapped.append(f"{tail} {cur}")
        else:
            overlapped.append(cur)
    return [c for c in overlapped if c.strip()]


def pythainlp_sentence_packer(
    text: str,
    counter: TokenCounter,
    chunk_size: int = 384,
    overlap_sents: int = 1,
    max_overlap_tokens: int = 96,
) -> list[str]:
    """Baseline 2: PyThaiNLP crfcut sentence packer WITHOUT Stage 0 or Stage 1."""
    if not text or not text.strip():
        return []
    spans = split_clauses_with_spans(text)
    sents = [text[s:e] for s, e in spans if text[s:e].strip()]
    if not sents:
        return []

    out: list[str] = []
    idx = 0
    prev_group: list[str] = []
    while idx < len(sents):
        cur: list[str] = []
        if overlap_sents > 0 and prev_group:
            ov = prev_group[-overlap_sents:]
            while ov and (
                counter.count("".join(ov)) > max_overlap_tokens
                or counter.count("".join(ov) + sents[idx]) > chunk_size
            ):
                ov = ov[1:]
            cur.extend(ov)

        while idx < len(sents) and counter.count("".join([*cur, sents[idx]])) <= chunk_size:
            cur.append(sents[idx])
            idx += 1
        if not cur:
            cur.append(sents[idx])
            idx += 1
        out.append("".join(cur))
        prev_group = cur
    return out


# ---------------------------------------------------------------------------
# Noise Injection (Separate Pattern from Training)
# ---------------------------------------------------------------------------

def inject_pdf_noise(text: str, seed: int = 42, newline_prob: float = 0.25) -> str:
    """Inject synthetic PDF parser noise (fake newlines + space drops) reproducibly."""
    rng = random.Random(seed)
    out: list[str] = []
    lines = text.splitlines()
    for line in lines:
        if len(line) > 40 and rng.random() < newline_prob * 2:
            # Break line mid-way
            cut = rng.randint(len(line) // 3, (2 * len(line)) // 3)
            out.append(line[:cut])
            out.append(line[cut:])
        else:
            out.append(line)
    noisy = "\n".join(out)
    # Occasional space drop
    if " " in noisy and rng.random() < 0.5:
        noisy = re.sub(r"(?<=[\u0E00-\u0E7F])\s+(?=[\u0E00-\u0E7F])", lambda m: "" if rng.random() < 0.2 else " ", noisy)
    return noisy


# ---------------------------------------------------------------------------
# Statistical Helpers: Document-level Cluster Bootstrap
# ---------------------------------------------------------------------------

def cluster_bootstrap_delta(
    doc_scores_a: Sequence[float],
    doc_scores_b: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean delta (A - B) and 95% CI via document-level cluster bootstrap."""
    assert len(doc_scores_a) == len(doc_scores_b)
    n = len(doc_scores_a)
    if n == 0:
        return {"mean_a": 0.0, "mean_b": 0.0, "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    arr_a = np.asarray(doc_scores_a, dtype=np.float64)
    arr_b = np.asarray(doc_scores_b, dtype=np.float64)
    rng = np.random.default_rng(seed)

    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[b] = arr_a[idx].mean() - arr_b[idx].mean()

    return {
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "delta": float(arr_a.mean() - arr_b.mean()),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
    }


# ---------------------------------------------------------------------------
# 1. Synthetic Benchmarks (Table/List Integrity, Normalizer P/R, Citation)
# ---------------------------------------------------------------------------

def run_synthetic_benchmarks(chunk_size: int = 256) -> dict[str, Any]:
    chunker = ClauseChunker(chunk_size=chunk_size, chunk_overlap=1)

    # A. Table & List Integrity
    table_total = 0
    table_intact = 0
    list_total = 0
    list_intact = 0
    citation_total = 0
    citation_exact = 0

    for trial in range(10):
        rows = "\n".join(
            f"| รายการ {i} | คำอธิบายค่าใช้จ่ายประจำเดือนที่ {i} ในสัญญา | {i * 500} |"
            for i in range(1, 18)
        )
        tbl_doc = f"# เอกสารชุดที่ {trial}\n| ลำดับ | รายละเอียด | จำนวน |\n| :--- | :--- | ---: |\n{rows}"
        chunks = chunker.chunk(tbl_doc)
        for ch in chunks:
            citation_total += 1
            if tbl_doc[ch.start_char:ch.end_char] == ch.text:
                citation_exact += 1
            if ch.block_type == "table":
                table_total += 1
                if "| ลำดับ | รายละเอียด | จำนวน |" in ch.contextual_text and "| :--- | :--- | ---: |" in ch.contextual_text:
                    table_intact += 1

        items = "\n".join(
            f"- ข้อที่ {i} ผู้รับจ้างต้องส่งมอบรายงานความก้าวหน้าและ\nเอกสารประกอบการตรวจรับงานภายในกำหนด"
            for i in range(1, 14)
        )
        lst_doc = f"## หน้าที่ผู้รับจ้าง\nรายการที่ต้องส่งมอบมีดังนี้:\n{items}"
        l_chunks = chunker.chunk(lst_doc)
        for ch in l_chunks:
            citation_total += 1
            if lst_doc[ch.start_char:ch.end_char] == ch.text:
                citation_exact += 1
            if ch.block_type == "list":
                list_total += 1
                if "รายการที่ต้องส่งมอบมีดังนี้:" in ch.contextual_text:
                    list_intact += 1

    # B. Normalizer Precision / Recall on synthetic multi-page docs
    tp = fp = fn = 0
    rng = random.Random(123)
    for doc_idx in range(20):
        n_pages = rng.randint(4, 8)
        pages: list[str] = []
        gt_removed_lines: set[tuple[int, int]] = set()
        for p in range(1, n_pages + 1):
            hdr = f"บริษัท ตัวอย่าง จำกัด — เอกสารลับภายใน"
            ftr = f"หน้า {p}/{n_pages}"
            body1 = f"เนื้อหาเฉพาะหน้าที่ {p} ของเอกสารฉบับที่ {doc_idx} ข้อความที่หนึ่ง"
            body2 = f"รายละเอียดเพิ่มเติมในหน้าที่ {p} ของเอกสารชุดทดสอบนี้"
            pages.append(f"{hdr}\n{body1}\n{body2}\n{ftr}")
            gt_removed_lines.add((p, 0))
            gt_removed_lines.add((p, 3))

        norm = normalize_pages(pages)
        # Check which lines survived in clean_text
        clean_lines_set = set(norm.clean_text.splitlines())
        for p_idx, page in enumerate(pages, start=1):
            for l_idx, line in enumerate(page.splitlines()):
                is_gt_noise = (p_idx, l_idx) in gt_removed_lines
                was_removed = line not in clean_lines_set
                if was_removed and is_gt_noise:
                    tp += 1
                elif was_removed and not is_gt_noise:
                    fp += 1
                elif not was_removed and is_gt_noise:
                    fn += 1

    norm_prec = tp / (tp + fp) if (tp + fp) else 0.0
    norm_rec = tp / (tp + fn) if (tp + fn) else 0.0
    integrity = (table_intact + list_intact) / max(1, table_total + list_total)

    return {
        "table_list_integrity": integrity,
        "table_intact": f"{table_intact}/{table_total}",
        "list_intact": f"{list_intact}/{list_total}",
        "citation_exactness": citation_exact / max(1, citation_total),
        "normalizer_precision": norm_prec,
        "normalizer_recall": norm_rec,
    }


# ---------------------------------------------------------------------------
# 2. CPU SLA Benchmark (1k / 10k / 50k tokens)
# ---------------------------------------------------------------------------

def run_cpu_sla(chunk_size: int = 384) -> dict[str, Any]:
    chunker = ClauseChunker(chunk_size=chunk_size, chunk_overlap=1)
    base_para = (
        "# หมวด 1 ข้อกำหนดทั่วไป\n"
        "หากผู้เช่าไม่ชำระค่าเช่าภายในกำหนด 30 วัน นับแต่วันครบกำหนด ให้ถือว่าสัญญาสิ้นสุดลงทันที "
        "ทั้งนี้ผู้ให้เช่ามีสิทธิเรียกค่าเสียหายและเข้าครอบครองทรัพย์สินที่เช่าได้โดยพลัน "
        "เว้นแต่ผู้เช่าจะได้แจ้งเหตุสุดวิสัยเป็นลายลักษณ์อักษรล่วงหน้า\n\n"
    )
    # Approximate target token sizes using heuristic counter
    counter = chunker._counter
    para_tokens = counter.count(base_para)

    results: dict[str, Any] = {}
    proc = psutil.Process(os.getpid())
    for label, target_toks in [("1k", 1000), ("10k", 10000), ("50k", 50000)]:
        reps = max(1, target_toks // max(1, para_tokens))
        doc_text = base_para * reps
        actual_toks = counter.count(doc_text)

        latencies_ms: list[float] = []
        cold_rss_mb = 0.0
        warm_peak_rss_mb = 0.0
        empty_hdr_count = 0
        total_chunks = 0

        runs = 5 if label != "50k" else 3
        for r_idx in range(runs):
            t0 = time.perf_counter()
            chunks = chunker.chunk(doc_text)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rss_mb = proc.memory_info().rss / (1024 * 1024)

            latencies_ms.append(dt_ms)
            if r_idx == 0:
                cold_rss_mb = rss_mb
            else:
                warm_peak_rss_mb = max(warm_peak_rss_mb, rss_mb)
            total_chunks = len(chunks)
            empty_hdr_count = sum(1 for c in chunks if not c.heading_path)

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        throughput = actual_toks / (p50 / 1000.0) if p50 > 0 else 0.0
        results[label] = {
            "actual_tokens": actual_toks,
            "throughput_tok_per_sec": round(throughput, 1),
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "cold_rss_mb": round(cold_rss_mb, 2),
            "warm_peak_rss_mb": round(warm_peak_rss_mb, 2),
            "empty_heading_pct": round(100.0 * empty_hdr_count / max(1, total_chunks), 2),
        }
    return results


# ---------------------------------------------------------------------------
# 3. FM-06 Matched Chunk Size & WangchanX-Legal-ThaiCCL-RAG
# ---------------------------------------------------------------------------

def _compute_fm06_stats(chunks_per_doc: list[list[str]], counter: TokenCounter) -> dict[str, float]:
    """Compute mean_tokens, p95_tokens, and avg_chunks_per_doc for FM-06 fairness verification."""
    tok_lens = [counter.count(c) for doc_chunks in chunks_per_doc for c in doc_chunks]
    counts = [len(doc_chunks) for doc_chunks in chunks_per_doc]
    if not tok_lens:
        return {"mean_tokens": 0.0, "p95_tokens": 0.0, "avg_chunks_per_doc": 0.0}
    return {
        "mean_tokens": round(float(np.mean(tok_lens)), 1),
        "p95_tokens": round(float(np.percentile(tok_lens, 95)), 1),
        "avg_chunks_per_doc": round(float(np.mean(counts)), 2),
    }


def _measure_fragmentation(
    docs_with_sections: list[tuple[str, list[str]]],
    chunks_per_doc: list[list[str]],
) -> list[float]:
    """Return per-document fragmentation rate (fraction of sections NOT contained intact in any single chunk)."""
    doc_rates: list[float] = []
    for (_, sections), chunks in zip(docs_with_sections, chunks_per_doc):
        if not sections:
            continue
        chunks_compact = [re.sub(r"\s+", "", ch) for ch in chunks]
        broken = 0
        for sec in sections:
            sec_compact = re.sub(r"\s+", "", sec.strip())
            if not sec_compact:
                continue
            if not any(sec_compact in ch_c for ch_c in chunks_compact):
                broken += 1
        doc_rates.append(broken / len(sections))
    return doc_rates


def run_wangchanx_legal_eval(
    st_model: Any,
    counter: TokenCounter,
    chunk_size: int = 384,
    max_docs: int = 30,
) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("airesearch/WangchanX-Legal-ThaiCCL-RAG", split="test")
    law_groups: dict[str, list[str]] = defaultdict(list)
    seen_secs: dict[str, set[str]] = defaultdict(set)
    law_qas: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for row in ds:
        q = str(row.get("question") or "").strip()
        contexts = row.get("positive_contexts") or []
        for ctx in contexts:
            meta = ctx.get("metadata") or {}
            law_id = str(meta.get("law_code") or meta.get("law_title") or "unknown")
            sec_txt = str(ctx.get("context") or ctx.get("text") or "").strip()
            if sec_txt and sec_txt not in seen_secs[law_id]:
                seen_secs[law_id].add(sec_txt)
                law_groups[law_id].append(sec_txt)
            if q and sec_txt and len(law_qas[law_id]) < 5:
                law_qas[law_id].append((q, sec_txt))

    # Assemble long documents (3 to 15 sections per law)
    docs_clean: list[tuple[str, list[str], list[tuple[str, str]]]] = []
    for law_id, secs in law_groups.items():
        if len(secs) >= 3:
            selected = secs[:15]
            selected_set = set(selected)
            qas = [(q, s) for q, s in law_qas[law_id] if s in selected_set]
            docs_clean.append(("\n\n".join(selected), selected, qas))
        if len(docs_clean) >= max_docs:
            break

    docs_noisy: list[tuple[str, list[str], list[tuple[str, str]]]] = [
        (inject_pdf_noise(txt, seed=100 + i), secs, qas) for i, (txt, secs, qas) in enumerate(docs_clean)
    ]

    class _CounterWrapper:
        def encode(self, s: str) -> list[int]:
            return [0] * counter.count(s)

    ducker = ClauseChunker(chunk_size=chunk_size, chunk_overlap=1, tokenizer=_CounterWrapper())

    splitters = {
        "duckerchunk": lambda t: [c.contextual_text for c in ducker.chunk(t)],
        "recursive": lambda t: token_matched_recursive_split(t, counter, chunk_size=chunk_size),
        "pythainlp": lambda t: pythainlp_sentence_packer(t, counter, chunk_size=chunk_size),
    }

    report: dict[str, Any] = {"num_docs": len(docs_clean)}
    for cond_name, dataset_cond in [("clean", docs_clean), ("noisy", docs_noisy)]:
        print(f"[WangchanX-Legal] Evaluating {cond_name} ({len(dataset_cond)} docs)...", flush=True)
        chunks_by_method: dict[str, list[list[str]]] = {
            name: [fn(txt) for txt, _, _ in dataset_cond]
            for name, fn in splitters.items()
        }
        frag_scores = {
            name: _measure_fragmentation([(txt, secs) for txt, secs, _ in dataset_cond], chunks_by_method[name])
            for name in splitters
        }
        fm06 = {name: _compute_fm06_stats(chunks_by_method[name], counter) for name in splitters}

        # Global Chunk Index Recall@5 + Coverage
        all_qas: list[tuple[int, str, str]] = []
        for d_idx, (_, _, qas) in enumerate(dataset_cond):
            for q, sec in qas:
                all_qas.append((d_idx, q, re.sub(r"\s+", "", sec.strip())))

        per_doc_recall: dict[str, list[float]] = {name: [] for name in splitters}
        per_doc_cov: dict[str, list[float]] = {name: [] for name in splitters}

        if all_qas:
            q_embs = st_model.encode([f"query: {q}" for _, q, _ in all_qas], normalize_embeddings=True, show_progress_bar=False)
            for name in splitters:
                global_chunks = [c for doc_chunks in chunks_by_method[name] for c in doc_chunks]
                global_compact = [re.sub(r"\s+", "", c) for c in global_chunks]
                if not global_chunks:
                    per_doc_recall[name] = [0.0] * len(dataset_cond)
                    per_doc_cov[name] = [0.0] * len(dataset_cond)
                    continue
                p_embs = st_model.encode([f"passage: {c}" for c in global_chunks], normalize_embeddings=True, show_progress_bar=False)
                sims = q_embs @ p_embs.T

                doc_hits: dict[int, list[int]] = defaultdict(list)
                doc_covs: dict[int, list[int]] = defaultdict(list)
                for qi, (d_idx, _, sec_compact) in enumerate(all_qas):
                    top5 = np.argsort(-sims[qi])[:5]
                    hit = int(any(sec_compact in global_compact[ci] or global_compact[ci] in sec_compact for ci in top5 if len(global_compact[ci]) > 20))
                    cov = int(any(sec_compact in gc for gc in global_compact))
                    doc_hits[d_idx].append(hit)
                    doc_covs[d_idx].append(cov)

                for d_idx in range(len(dataset_cond)):
                    if doc_hits[d_idx]:
                        per_doc_recall[name].append(float(np.mean(doc_hits[d_idx])))
                        per_doc_cov[name].append(float(np.mean(doc_covs[d_idx])))
                    else:
                        per_doc_recall[name].append(0.0)
                        per_doc_cov[name].append(0.0)

        report[cond_name] = {
            "fragmentation": {
                "ducker_vs_recursive": cluster_bootstrap_delta(frag_scores["duckerchunk"], frag_scores["recursive"]),
                "ducker_vs_pythainlp": cluster_bootstrap_delta(frag_scores["duckerchunk"], frag_scores["pythainlp"]),
            },
            "recall_at_5_global": {
                "ducker_vs_recursive": cluster_bootstrap_delta(per_doc_recall["duckerchunk"], per_doc_recall["recursive"]),
                "ducker_vs_pythainlp": cluster_bootstrap_delta(per_doc_recall["duckerchunk"], per_doc_recall["pythainlp"]),
            },
            "coverage": {name: round(float(np.mean(v)), 4) for name, v in per_doc_cov.items()},
            "fm06_stats": fm06,
        }
    return report


# ---------------------------------------------------------------------------
# 4. iapp_wiki_qa_squad (100+ Docs Global Chunk Index Recall@5 + Coverage)
# ---------------------------------------------------------------------------

def run_iapp_wiki_eval(
    st_model: Any,
    chunk_size: int = 384,
    max_docs: int = 100,
) -> dict[str, Any]:
    from datasets import load_dataset

    hf_tok = st_model.tokenizer

    class _HFTokWrapper:
        def encode(self, s: str) -> list[int]:
            return hf_tok.encode(s, add_special_tokens=False)

    counter = TokenCounter(_HFTokWrapper())
    ducker = ClauseChunker(chunk_size=chunk_size, chunk_overlap=1, tokenizer=_HFTokWrapper())

    ds = load_dataset("iapp/iapp_wiki_qa_squad", split="test")
    article_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds:
        art_id = str(row.get("article_id") or row.get("title") or row.get("id"))
        article_groups[art_id].append(row)

    # Assemble 100+ documents (1-2 articles per doc depending on available articles)
    art_items = list(article_groups.items())
    step = 1 if len(art_items) >= max_docs else 1
    assembled_docs: list[tuple[str, list[tuple[str, str]]]] = []
    for i in range(0, len(art_items), step):
        batch = art_items[i : i + step]
        paras: list[str] = []
        qas: list[tuple[str, str]] = []
        seen_ctx: set[str] = set()
        for _, rows in batch:
            for r in rows:
                ctx = str(r.get("context") or "").strip()
                if ctx and ctx not in seen_ctx:
                    seen_ctx.add(ctx)
                    paras.append(ctx)
                q = str(r.get("question") or "").strip()
                ans_list = (r.get("answers") or {}).get("text") or []
                if q and ans_list and ans_list[0].strip():
                    qas.append((q, ans_list[0].strip()))
        if paras and qas:
            assembled_docs.append(("\n\n".join(paras), qas[:3]))
        if len(assembled_docs) >= max_docs:
            break

    splitters = {
        "duckerchunk": lambda t: [c.contextual_text for c in ducker.chunk(t)],
        "recursive": lambda t: token_matched_recursive_split(t, counter, chunk_size=chunk_size),
        "pythainlp": lambda t: pythainlp_sentence_packer(t, counter, chunk_size=chunk_size),
    }

    def _eval_condition(noisy: bool) -> dict[str, Any]:
        print(f"[iapp_wiki] Evaluating Global Index noisy={noisy} ({len(assembled_docs)} docs)...", flush=True)
        chunks_by_method: dict[str, list[list[str]]] = {k: [] for k in splitters}
        for d_idx, (doc_text, _) in enumerate(assembled_docs):
            txt = inject_pdf_noise(doc_text, seed=500 + d_idx) if noisy else doc_text
            for name, fn in splitters.items():
                chunks_by_method[name].append(fn(txt))

        fm06 = {name: _compute_fm06_stats(chunks_by_method[name], counter) for name in splitters}

        # Global Chunk Index across all assembled docs
        all_qas: list[tuple[int, str, str]] = []
        for d_idx, (_, qas) in enumerate(assembled_docs):
            for q, ans in qas:
                all_qas.append((d_idx, q, ans))

        q_embs = st_model.encode([f"query: {q}" for _, q, _ in all_qas], normalize_embeddings=True, show_progress_bar=False)
        per_doc_recall: dict[str, list[float]] = {k: [] for k in splitters}
        per_doc_cov: dict[str, list[float]] = {k: [] for k in splitters}

        for name in splitters:
            global_chunks = [c for doc_chunks in chunks_by_method[name] for c in doc_chunks]
            global_compact = [re.sub(r"\s+", "", c) for c in global_chunks]
            if not global_chunks:
                per_doc_recall[name] = [0.0] * len(assembled_docs)
                per_doc_cov[name] = [0.0] * len(assembled_docs)
                continue
            p_embs = st_model.encode([f"passage: {c}" for c in global_chunks], normalize_embeddings=True, show_progress_bar=False)
            sims = q_embs @ p_embs.T

            doc_hits: dict[int, list[int]] = defaultdict(list)
            doc_covs: dict[int, list[int]] = defaultdict(list)
            for qi, (d_idx, _, ans) in enumerate(all_qas):
                ans_compact = re.sub(r"\s+", "", ans)
                top5 = np.argsort(-sims[qi])[:5]
                hit = int(any(ans_compact in global_compact[ci] for ci in top5))
                cov = int(any(ans_compact in gc for gc in global_compact))
                doc_hits[d_idx].append(hit)
                doc_covs[d_idx].append(cov)

            for d_idx in range(len(assembled_docs)):
                per_doc_recall[name].append(float(np.mean(doc_hits[d_idx])) if doc_hits[d_idx] else 0.0)
                per_doc_cov[name].append(float(np.mean(doc_covs[d_idx])) if doc_covs[d_idx] else 0.0)

        return {
            "ducker_vs_recursive": cluster_bootstrap_delta(per_doc_recall["duckerchunk"], per_doc_recall["recursive"]),
            "ducker_vs_pythainlp": cluster_bootstrap_delta(per_doc_recall["duckerchunk"], per_doc_recall["pythainlp"]),
            "coverage": {k: round(float(np.mean(v)), 4) for k, v in per_doc_cov.items()},
            "fm06_stats": fm06,
        }

    return {
        "num_docs": len(assembled_docs),
        "clean": _eval_condition(noisy=False),
        "noisy": _eval_condition(noisy=True),
    }


def export_error_analysis_50_cases(
    st_model: Any,
    counter: TokenCounter,
    out_path: Path,
    chunk_size: int = 384,
    max_cases: int = 50,
    seed: int = 42,
) -> dict[str, int]:
    """Collect up to 50 failure cases on Noisy WangchanX-Legal + iapp_wiki and write Markdown template."""
    from datasets import load_dataset

    class _CounterWrapper:
        def encode(self, s: str) -> list[int]:
            return [0] * counter.count(s)

    ducker = ClauseChunker(chunk_size=chunk_size, chunk_overlap=1, tokenizer=_CounterWrapper())
    cases: list[dict[str, Any]] = []

    # 1. WangchanX-Legal (Noisy) -> fragmented & recall_miss
    ds_legal = load_dataset("airesearch/WangchanX-Legal-ThaiCCL-RAG", split="test")
    law_groups: dict[str, list[str]] = defaultdict(list)
    seen_secs: dict[str, set[str]] = defaultdict(set)
    law_qas: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for row in ds_legal:
        q = str(row.get("question") or "").strip()
        for ctx in row.get("positive_contexts") or []:
            meta = ctx.get("metadata") or {}
            law_id = str(meta.get("law_code") or meta.get("law_title") or "unknown")
            sec_txt = str(ctx.get("context") or ctx.get("text") or "").strip()
            if sec_txt and sec_txt not in seen_secs[law_id]:
                seen_secs[law_id].add(sec_txt)
                law_groups[law_id].append(sec_txt)
            if q and sec_txt and len(law_qas[law_id]) < 5:
                law_qas[law_id].append((q, sec_txt))

    legal_docs: list[tuple[str, str, list[str], list[tuple[str, str]]]] = []
    for law_id, secs in law_groups.items():
        if len(secs) >= 3:
            sel = secs[:15]
            sel_set = set(sel)
            qas = [(q, s) for q, s in law_qas[law_id] if s in sel_set]
            legal_docs.append((law_id, "\n\n".join(sel), sel, qas))
        if len(legal_docs) >= 60:
            break

    legal_global_chunks: list[str] = []
    legal_global_compact: list[str] = []
    legal_qas_flat: list[tuple[str, str, str, str]] = []  # (law_id, noisy_doc, q, sec)

    for d_idx, (law_id, doc_txt, secs, qas) in enumerate(legal_docs):
        noisy_doc = inject_pdf_noise(doc_txt, seed=100 + d_idx)
        chunks = [c.contextual_text for c in ducker.chunk(noisy_doc)]
        chunks_compact = [re.sub(r"\s+", "", ch) for ch in chunks]
        legal_global_chunks.extend(chunks)
        legal_global_compact.extend(chunks_compact)

        for sec in secs:
            sec_c = re.sub(r"\s+", "", sec.strip())
            if sec_c and not any(sec_c in cc for cc in chunks_compact):
                # Find noisy excerpt around first 40 chars
                anchor = re.sub(r"\s+", "", sec[:30])
                excerpt = noisy_doc[:400]
                for pos in range(0, max(1, len(noisy_doc) - 60), 40):
                    if anchor[:10] in re.sub(r"\s+", "", noisy_doc[pos:pos + 120]):
                        excerpt = noisy_doc[max(0, pos - 60):pos + 340]
                        break
                # Pick nearby chunks
                rel_chunks = [ch for ch, cc in zip(chunks, chunks_compact) if anchor[:10] in cc][:3]
                if not rel_chunks:
                    rel_chunks = chunks[:2]
                cases.append(
                    {
                        "dataset": "WangchanX-Legal (Noisy)",
                        "failure_type": "fragmented",
                        "query": f"[law_id={law_id}] Evidence Section",
                        "evidence_text": sec[:500] + ("..." if len(sec) > 500 else ""),
                        "noisy_input_excerpt": excerpt,
                        "duckerchunk_chunks": rel_chunks,
                    }
                )
        for q, sec in qas:
            legal_qas_flat.append((law_id, noisy_doc, q, sec))

    if legal_qas_flat and legal_global_chunks:
        q_embs = st_model.encode([f"query: {q}" for _, _, q, _ in legal_qas_flat], normalize_embeddings=True, show_progress_bar=False)
        p_embs = st_model.encode([f"passage: {c}" for c in legal_global_chunks], normalize_embeddings=True, show_progress_bar=False)
        sims = q_embs @ p_embs.T
        for qi, (law_id, noisy_doc, q, sec) in enumerate(legal_qas_flat):
            sec_c = re.sub(r"\s+", "", sec.strip())
            top5 = np.argsort(-sims[qi])[:5]
            hit = any(sec_c in legal_global_compact[ci] or legal_global_compact[ci] in sec_c for ci in top5 if len(legal_global_compact[ci]) > 20)
            if not hit:
                cases.append(
                    {
                        "dataset": "WangchanX-Legal (Noisy)",
                        "failure_type": "recall_miss",
                        "query": q,
                        "evidence_text": sec[:400] + ("..." if len(sec) > 400 else ""),
                        "noisy_input_excerpt": noisy_doc[:400],
                        "duckerchunk_chunks": [legal_global_chunks[ci] for ci in top5[:3]],
                    }
                )

    # 2. iapp_wiki (Noisy) -> recall_miss on Global Chunk Index
    ds_wiki = load_dataset("iapp/iapp_wiki_qa_squad", split="test")
    art_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds_wiki:
        art_id = str(row.get("article_id") or row.get("title") or row.get("id"))
        art_groups[art_id].append(row)

    wiki_docs: list[tuple[str, list[tuple[str, str]]]] = []
    for _, rows in art_groups.items():
        paras: list[str] = []
        qas: list[tuple[str, str]] = []
        seen_ctx: set[str] = set()
        for r in rows:
            ctx = str(r.get("context") or "").strip()
            if ctx and ctx not in seen_ctx:
                seen_ctx.add(ctx)
                paras.append(ctx)
            q = str(r.get("question") or "").strip()
            ans_list = (r.get("answers") or {}).get("text") or []
            if q and ans_list and ans_list[0].strip():
                qas.append((q, ans_list[0].strip()))
        if paras and qas:
            wiki_docs.append(("\n\n".join(paras), qas[:3]))
        if len(wiki_docs) >= 150:
            break

    wiki_chunks: list[str] = []
    wiki_qas_flat: list[tuple[str, str, str]] = []
    for d_idx, (doc_txt, qas) in enumerate(wiki_docs):
        noisy_doc = inject_pdf_noise(doc_txt, seed=500 + d_idx)
        wiki_chunks.extend([c.contextual_text for c in ducker.chunk(noisy_doc)])
        for q, ans in qas:
            wiki_qas_flat.append((noisy_doc, q, ans))

    if wiki_qas_flat and wiki_chunks:
        q_embs = st_model.encode([f"query: {q}" for _, q, _ in wiki_qas_flat], normalize_embeddings=True, show_progress_bar=False)
        p_embs = st_model.encode([f"passage: {c}" for c in wiki_chunks], normalize_embeddings=True, show_progress_bar=False)
        sims = q_embs @ p_embs.T
        for qi, (noisy_doc, q, ans) in enumerate(wiki_qas_flat):
            top5 = np.argsort(-sims[qi])[:5]
            if not any(ans in wiki_chunks[ci] for ci in top5):
                cases.append(
                    {
                        "dataset": "iapp_wiki (Noisy)",
                        "failure_type": "recall_miss",
                        "query": q,
                        "evidence_text": ans,
                        "noisy_input_excerpt": noisy_doc[:400],
                        "duckerchunk_chunks": [wiki_chunks[ci] for ci in top5[:3]],
                    }
                )

    rng = random.Random(seed)
    total_found = len(cases)
    if len(cases) > max_cases:
        cases = rng.sample(cases, max_cases)

    # Write Markdown report
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Stage 3: 50-Case Error Analysis (Noisy Set)",
        "",
        f"> **Total Failure Pool Found:** {total_found} | **Sampled Cases:** {len(cases)} (Seed={seed})",
        "> **เกณฑ์เข้า v0.2 Neural:** Boundary Error >= 40% (20+ / 50 เคส)",
        "",
    ]
    counts: dict[str, int] = defaultdict(int)
    for idx, c in enumerate(cases, start=1):
        counts[f"{c['dataset']}::{c['failure_type']}"] += 1
        lines.extend(
            [
                f"## Case {idx:02d} — `{c['dataset']}` | `{c['failure_type']}`",
                f"* **Query / Target:** {c['query']}",
                f"* **Evidence Text:** `{c['evidence_text']}`",
                "* **Noisy Input Excerpt:**",
                "```text",
                c["noisy_input_excerpt"],
                "```",
                "* **DuckerChunk Output (Top/Nearby Chunks):**",
            ]
        )
        for j, ch_txt in enumerate(c["duckerchunk_chunks"], start=1):
            lines.append(f"  {j}. `{ch_txt[:300]}{'...' if len(ch_txt) > 300 else ''}`")
        lines.extend(
            [
                "* **สาเหตุ (เลือก 1 ข้อ):** `[ ] Boundary Error` | `[ ] Normalizer` | `[ ] Guardrail` | `[ ] Packer` | `[ ] Embedder`",
                "",
            ]
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {"total_found": total_found, "sampled": len(cases), **{k: v for k, v in counts.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate G1 Evaluation Harness for duckerchunk")
    parser.add_argument("--mode", choices=["quick", "full", "error-analysis"], default="quick")
    parser.add_argument("--chunk-size", type=int, default=384)
    parser.add_argument("--legal-docs", type=int, default=30)
    parser.add_argument("--wiki-docs", type=int, default=100)
    parser.add_argument("--out", type=str, default="docs/error_analysis_50_cases.md")
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.mode in ("quick", "full"):
        out["synthetic"] = run_synthetic_benchmarks(chunk_size=256)
        out["cpu_sla"] = run_cpu_sla(chunk_size=args.chunk_size)

    if args.mode in ("full", "error-analysis"):
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer("intfloat/multilingual-e5-small")
        hf_tok = st.tokenizer

        class _HFTok:
            def encode(self, s: str) -> list[int]:
                return hf_tok.encode(s, add_special_tokens=False)

        counter = TokenCounter(_HFTok())
        if args.mode == "full":
            out["wangchanx_legal"] = run_wangchanx_legal_eval(st, counter, chunk_size=args.chunk_size, max_docs=args.legal_docs)
            out["iapp_wiki"] = run_iapp_wiki_eval(st, chunk_size=args.chunk_size, max_docs=args.wiki_docs)
        else:
            out["error_analysis"] = export_error_analysis_50_cases(
                st, counter, out_path=Path(args.out), chunk_size=args.chunk_size, max_cases=50, seed=42
            )

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
