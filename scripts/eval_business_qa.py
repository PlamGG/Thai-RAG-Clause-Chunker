"""Real-PDF 30-Q&A Global Retrieval Benchmark (data/business_qa_30.json).

Compares:
  1. Token-matched Recursive (HF tokenizer, chunk_size=384)
  2. PyThaiNLP Sentence Packer (HF tokenizer, chunk_size=384)
  3. duckerchunk v1.0.0 (HF tokenizer, chunk_size=384, list[str] page input)

Metrics:
  - Recall@5 (with 95% Bootstrap CI, 1000 resamples, seed=42)
  - Coverage (space-insensitive match)
  - Page Citation Accuracy (duckerchunk page_range vs expected_page)
  - FM-06 (mean_tokens, p95_tokens, total_chunks)
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import numpy as np
import pymupdf4llm
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import pythainlp_sentence_packer, token_matched_recursive_split  # noqa: E402

from duckerchunk import ClauseChunker
from duckerchunk.packer import TokenCounter


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    rng = random.Random(seed)
    n = len(scores_a)
    deltas = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        ma = sum(scores_a[i] for i in idxs) / n
        mb = sum(scores_b[i] for i in idxs) / n
        deltas.append(ma - mb)
    deltas.sort()
    mean_a = sum(scores_a) / n
    mean_b = sum(scores_b) / n
    return {
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "delta": round(mean_a - mean_b, 4),
        "ci_low": round(deltas[int(0.025 * n_boot)], 4),
        "ci_high": round(deltas[int(0.975 * n_boot)], 4),
    }


def _bootstrap_single_ci(scores: list[float], n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    rng = random.Random(seed)
    n = len(scores)
    means = sorted(sum(scores[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean": round(sum(scores) / n, 4),
        "ci_low": round(means[int(0.025 * n_boot)], 4),
        "ci_high": round(means[int(0.975 * n_boot)], 4),
    }


def _pythainlp_pack(text: str, tok: Any, chunk_size: int = 384) -> list[str]:
    sents = [s.strip() for s in sent_tokenize(text, engine="crfcut") if s.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for s in sents:
        st = len(tok.encode(s, add_special_tokens=False))
        if cur and cur_tok + st > chunk_size:
            chunks.append(" ".join(cur))
            cur = [s]
            cur_tok = st
        else:
            cur.append(s)
            cur_tok += st
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def main() -> None:
    qa_path = Path("data/business_qa_30.json")
    qa_items = json.loads(qa_path.read_text(encoding="utf-8"))

    pdf_dir = Path("data/business_pdfs")
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    print("Loading intfloat/multilingual-e5-small...", flush=True)
    st = SentenceTransformer("intfloat/multilingual-e5-small")
    hf_tok = st.tokenizer
    counter = TokenCounter(hf_tok)
    ducker = ClauseChunker(chunk_size=384, chunk_overlap=1, tokenizer=hf_tok)

    # Build Global Index per method across all 5 PDFs
    corpus_rec: list[dict[str, Any]] = []
    corpus_pythai: list[dict[str, Any]] = []
    corpus_ducker: list[dict[str, Any]] = []

    for p in pdf_files:
        print(f"Extracting & chunking {p.name}...", flush=True)
        page_dicts = pymupdf4llm.to_markdown(str(p), page_chunks=True)
        pages = [str(d.get("text") or "") for d in page_dicts]
        joined_raw = "\n".join(pages)

        for txt in token_matched_recursive_split(joined_raw, counter, chunk_size=384):
            corpus_rec.append(
                {
                    "source_pdf": p.name,
                    "text": txt,
                    "compact": _compact(txt),
                    "tokens": counter.count(txt),
                }
            )

        for txt in pythainlp_sentence_packer(joined_raw, counter, chunk_size=384):
            corpus_pythai.append(
                {
                    "source_pdf": p.name,
                    "text": txt,
                    "compact": _compact(txt),
                    "tokens": counter.count(txt),
                }
            )

        for ch in ducker.chunk(pages):
            corpus_ducker.append(
                {
                    "source_pdf": p.name,
                    "text": ch.contextual_text,
                    "compact": _compact(ch.contextual_text),
                    "tokens": ch.token_count,
                    "page_range": ch.page_range,
                }
            )

    queries = [f"query: {q['question']}" for q in qa_items]
    q_embs = st.encode(queries, normalize_embeddings=True, show_progress_bar=False)

    results: dict[str, Any] = {}
    hits_by_method: dict[str, list[float]] = {}

    for name, corpus in [
        ("recursive", corpus_rec),
        ("pythainlp", corpus_pythai),
        ("duckerchunk", corpus_ducker),
    ]:
        print(f"Encoding {len(corpus)} chunks for {name}...", flush=True)
        passages = [f"passage: {c['text']}" for c in corpus]
        p_embs = st.encode(passages, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        sims = np.matmul(q_embs, p_embs.T)

        recalls: list[float] = []
        coverages: list[float] = []
        page_hits_all: list[float] = []
        page_hits_retrieved: list[float] = []
        misses: list[dict[str, Any]] = []

        for qi, q in enumerate(qa_items):
            ans_c = _compact(q["answer_span"])
            has_cov = any(
                c["source_pdf"] == q["source_pdf"] and ans_c in c["compact"]
                for c in corpus
            )
            coverages.append(1.0 if has_cov else 0.0)

            top5_idx = np.argsort(-sims[qi])[:5]
            hit = False
            page_ok = False
            for idx in top5_idx:
                cand = corpus[int(idx)]
                if cand["source_pdf"] == q["source_pdf"] and ans_c in cand["compact"]:
                    hit = True
                    pr = cand.get("page_range")
                    if pr and pr[0] <= q["expected_page"] <= pr[1]:
                        page_ok = True
                    break

            recalls.append(1.0 if hit else 0.0)
            if name == "duckerchunk":
                page_hits_all.append(1.0 if page_ok else 0.0)
                if hit:
                    page_hits_retrieved.append(1.0 if page_ok else 0.0)
            if not hit:
                misses.append({"id": q["id"], "source_pdf": q["source_pdf"], "has_cov": has_cov})

        hits_by_method[name] = recalls
        toks = [c["tokens"] for c in corpus]
        entry: dict[str, Any] = {
            "total_chunks": len(corpus),
            "recall_at_5": _bootstrap_single_ci(recalls),
            "coverage": round(sum(coverages) / len(coverages), 4),
            "mean_tokens": round(float(np.mean(toks)), 1),
            "p95_tokens": round(float(np.percentile(toks, 95)), 1),
            "missed_queries": misses,
        }
        if name == "duckerchunk":
            entry["page_citation_accuracy_overall"] = round(
                sum(page_hits_all) / len(page_hits_all), 4
            )
            entry["page_citation_accuracy_on_retrieved"] = round(
                sum(page_hits_retrieved) / max(1, len(page_hits_retrieved)), 4
            )
        results[name] = entry

    results["comparisons"] = {
        "ducker_vs_recursive": _bootstrap_ci(
            hits_by_method["duckerchunk"], hits_by_method["recursive"]
        ),
        "ducker_vs_pythainlp": _bootstrap_ci(
            hits_by_method["duckerchunk"], hits_by_method["pythainlp"]
        ),
    }

    out_path = Path("data/business_qa_30_results.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
