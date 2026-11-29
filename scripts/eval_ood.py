"""OOD Benchmark & Multi-Domain Stress Test for duckerchunk (v0.1/v1.0).

Part 1: OOD RAG Retrieval on `openthaigpt/thai-qa-rag-answer-dataset` (150 examples, streaming=True)
Part 2: Multi-Domain OOD Stress & Invariant Test on 4 streaming domains:
  1. pythainlp/thai-financial-dataset (100 docs)
  2. pythainlp/thaigov-v2-corpus-31032024 (100 docs)
  3. pythainlp/thai-tnhc2-books (20 books)
  4. pythainlp/thai-it-books (7 books)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

# Allow importing helpers from scripts/evaluate.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (  # noqa: E402
    cluster_bootstrap_delta,
    inject_pdf_noise,
    pythainlp_sentence_packer,
    token_matched_recursive_split,
)

from duckerchunk import ClauseChunker  # noqa: E402
from duckerchunk.packer import TokenCounter  # noqa: E402

_LEADING_COMBINING_RE = re.compile(r"^[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]")


def _extract_context_from_instruction(instruction: str) -> str:
    """Strip common prompt wrapper from instruction if present, keeping the raw context."""
    text = instruction.strip()
    # Common format in thai-qa-rag-answer-dataset: "... บริบท: ... คำถาม: ..." or raw text
    for marker in ("\nคำถาม:", "\nQuestion:", "\n### คำถาม"):
        if marker in text:
            text = text.split(marker, 1)[0].strip()
    for prefix in ("บริบท:", "Context:", "ข้อมูลอ้างอิง:"):
        if prefix in text:
            text = text.split(prefix, 1)[1].strip()
    return text


def run_ood_rag_benchmark(
    st_model: Any,
    counter: TokenCounter,
    chunk_size: int = 384,
    target_examples: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    """Part 1: OOD RAG Retrieval on openthaigpt/thai-qa-rag-answer-dataset."""
    print(f"[Part 1] Streaming openthaigpt/thai-qa-rag-answer-dataset ({target_examples} examples)...", flush=True)
    ds = load_dataset("openthaigpt/thai-qa-rag-answer-dataset", split="train", streaming=True)
    ds_shuffled = ds.shuffle(seed=seed, buffer_size=1000)

    examples: list[tuple[str, str, str]] = []  # (context, question, answer)
    seen_ctx: set[str] = set()
    for row in ds_shuffled:
        q = str(row.get("input") or "").strip()
        ans = str(row.get("answer") or "").strip()
        raw_inst = str(row.get("instruction") or "").strip()
        ctx = _extract_context_from_instruction(raw_inst)
        if not q or len(ans) < 2 or len(ctx) < 80:
            continue
        if ans not in ctx:
            continue
        if ctx in seen_ctx:
            continue
        seen_ctx.add(ctx)
        examples.append((ctx, q, ans))
        if len(examples) >= target_examples:
            break

    class _CounterWrapper:
        def encode(self, s: str) -> list[int]:
            return [0] * counter.count(s)

    ducker = ClauseChunker(chunk_size=chunk_size, chunk_overlap=1, tokenizer=_CounterWrapper())
    splitters = {
        "duckerchunk": lambda t: [c.contextual_text for c in ducker.chunk(t)],
        "recursive": lambda t: token_matched_recursive_split(t, counter, chunk_size=chunk_size),
        "pythainlp": lambda t: pythainlp_sentence_packer(t, counter, chunk_size=chunk_size),
    }

    report: dict[str, Any] = {"num_examples": len(examples)}
    for cond_name, noisy in [("clean", False), ("noisy", True)]:
        print(f"[Part 1] Evaluating Global Index ({cond_name}, {len(examples)} examples)...", flush=True)
        chunks_by_method: dict[str, list[list[str]]] = {k: [] for k in splitters}
        for idx, (ctx, _, _) in enumerate(examples):
            txt = inject_pdf_noise(ctx, seed=seed + idx) if noisy else ctx
            for name, fn in splitters.items():
                chunks_by_method[name].append(fn(txt))

        fm06 = {}
        for name, doc_chunks in chunks_by_method.items():
            toks = [counter.count(c) for d in doc_chunks for c in d]
            fm06[name] = {
                "mean_tokens": round(float(np.mean(toks)), 1) if toks else 0.0,
                "p95_tokens": round(float(np.percentile(toks, 95)), 1) if toks else 0.0,
                "total_chunks": len(toks),
            }

        q_embs = st_model.encode([f"query: {q}" for _, q, _ in examples], normalize_embeddings=True, show_progress_bar=False)
        recalls: dict[str, list[float]] = {}
        coverages: dict[str, list[float]] = {}

        for name in splitters:
            global_chunks = [c for d in chunks_by_method[name] for c in d]
            p_embs = st_model.encode([f"passage: {c}" for c in global_chunks], normalize_embeddings=True, show_progress_bar=False)
            sims = q_embs @ p_embs.T

            r_list: list[float] = []
            c_list: list[float] = []
            for qi, (_, _, ans) in enumerate(examples):
                top5 = np.argsort(-sims[qi])[:5]
                r_list.append(float(any(ans in global_chunks[ci] for ci in top5)))
                c_list.append(float(any(ans in gc for gc in global_chunks)))
            recalls[name] = r_list
            coverages[name] = c_list

        report[cond_name] = {
            "recall_at_5": {
                "duckerchunk": round(float(np.mean(recalls["duckerchunk"])), 4),
                "recursive": round(float(np.mean(recalls["recursive"])), 4),
                "pythainlp": round(float(np.mean(recalls["pythainlp"])), 4),
                "ducker_vs_recursive": cluster_bootstrap_delta(recalls["duckerchunk"], recalls["recursive"]),
                "ducker_vs_pythainlp": cluster_bootstrap_delta(recalls["duckerchunk"], recalls["pythainlp"]),
            },
            "coverage": {k: round(float(np.mean(v)), 4) for k, v in coverages.items()},
            "fm06_stats": fm06,
        }
    return report


def run_multidomain_stress_test(
    counter: TokenCounter,
    chunk_size: int = 384,
    seed: int = 42,
) -> dict[str, Any]:
    """Part 2: Multi-Domain OOD Stress & Invariant Test on 4 streaming domains."""
    domains = [
        ("pythainlp/thai-financial-dataset", "text", 100),
        ("pythainlp/thaigov-v2-corpus-31032024", "context", 100),
        ("pythainlp/thai-tnhc2-books", "text", 20),
        ("pythainlp/thai-it-books", "text", 7),
    ]

    class _CounterWrapper:
        def encode(self, s: str) -> list[int]:
            return [0] * counter.count(s)

    chunker = ClauseChunker(chunk_size=chunk_size, chunk_overlap=1, tokenizer=_CounterWrapper())
    proc = psutil.Process(os.getpid())
    results: dict[str, Any] = {}

    for repo_id, col_name, limit in domains:
        print(f"[Part 2] Streaming {repo_id} (limit={limit})...", flush=True)
        ds = load_dataset(repo_id, split="train", streaming=True)
        docs: list[str] = []
        for row in ds:
            val = str(row.get(col_name) or "").strip()
            if val:
                docs.append(val)
            if len(docs) >= limit:
                break

        domain_report: dict[str, Any] = {"num_docs": len(docs)}
        for cond_name, noisy in [("clean", False), ("noisy", True)]:
            print(f"[Part 2] Stress testing {repo_id} ({cond_name})...", flush=True)
            crashes = 0
            total_chunks = 0
            citation_ok = 0
            hard_inv_ok = 0
            grapheme_safe_ok = 0
            tok_lengths: list[int] = []
            violations: list[dict[str, Any]] = []

            total_input_tokens = 0
            t0 = time.perf_counter()
            peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

            for d_idx, doc_txt in enumerate(docs):
                raw_input = inject_pdf_noise(doc_txt, seed=seed + d_idx) if noisy else doc_txt
                total_input_tokens += counter.count(raw_input)
                try:
                    chunks = chunker.chunk(raw_input)
                except Exception as exc:
                    crashes += 1
                    if len(violations) < 5:
                        violations.append({"type": "CRASH", "doc_idx": d_idx, "error": repr(exc)})
                    continue

                peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
                for ch in chunks:
                    total_chunks += 1
                    tok_lengths.append(ch.token_count)

                    is_cit = raw_input[ch.start_char : ch.end_char] == ch.text
                    is_inv = ch.token_count <= chunk_size
                    is_graph = not bool(_LEADING_COMBINING_RE.match(ch.text.lstrip()))

                    if is_cit:
                        citation_ok += 1
                    elif len(violations) < 5:
                        violations.append({"type": "CITATION", "doc_idx": d_idx, "text_head": ch.text[:40]})

                    if is_inv:
                        hard_inv_ok += 1
                    elif len(violations) < 5:
                        violations.append({"type": "HARD_INVARIANT", "doc_idx": d_idx, "tokens": ch.token_count})

                    if is_graph:
                        grapheme_safe_ok += 1
                    elif len(violations) < 5:
                        violations.append({"type": "GRAPHEME_SPLIT", "doc_idx": d_idx, "text_head": ch.text[:30]})

            elapsed_s = max(1e-6, time.perf_counter() - t0)
            domain_report[cond_name] = {
                "zero_crash_pct": round(100.0 * (len(docs) - crashes) / max(1, len(docs)), 2),
                "total_chunks": total_chunks,
                "citation_exactness_pct": round(100.0 * citation_ok / max(1, total_chunks), 2),
                "hard_invariant_pct": round(100.0 * hard_inv_ok / max(1, total_chunks), 2),
                "grapheme_safety_pct": round(100.0 * grapheme_safe_ok / max(1, total_chunks), 2),
                "mean_tokens": round(float(np.mean(tok_lengths)), 1) if tok_lengths else 0.0,
                "p95_tokens": round(float(np.percentile(tok_lengths, 95)), 1) if tok_lengths else 0.0,
                "throughput_tok_per_sec": round(total_input_tokens / elapsed_s, 1),
                "peak_rss_mb": round(peak_rss_mb, 2),
                "sample_violations": violations,
            }
        results[repo_id] = domain_report
    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="OOD Benchmark & Multi-Domain Stress Test")
    parser.add_argument("--part", choices=["all", "1", "2"], default="all")
    args = parser.parse_args()

    st = SentenceTransformer("intfloat/multilingual-e5-small")
    hf_tok = st.tokenizer

    class _HFTok:
        def encode(self, s: str) -> list[int]:
            return hf_tok.encode(s, add_special_tokens=False)

    counter = TokenCounter(_HFTok())

    out: dict[str, Any] = {}
    if args.part in ("all", "1"):
        out["part1_ood_rag"] = run_ood_rag_benchmark(st, counter, chunk_size=384, target_examples=150, seed=42)
    if args.part in ("all", "2"):
        out["part2_multidomain_stress"] = run_multidomain_stress_test(counter, chunk_size=384, seed=42)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
