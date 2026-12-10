"""Baseline (naive) RAG pipeline for Part B academic demonstration.

Deliberately reflects the Trust helpdesk weaknesses identified in Case Study 120:
1. Fixed-size character chunking (splits rules from their Conditions & Exceptions).
2. No scheme metadata filtering (retrieves across CRSS and CDFSS together).
3. No corpus version control (superseded circulars DOC01, DOC03, DOC05 remain active).
4. Generic prompt without explicit exception or refusal instructions.
5. No post-generation citation checking.

Synthetic data notice: operates strictly on synthetic circulars created for this project.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from part_b_demo.pipeline.common import (
    RESULTS_DIR,
    Chunk,
    RetrievedChunk,
    build_faiss_index,
    call_llm,
    extract_cited_doc_ids,
    load_corpus_metadata,
    load_document_text,
    load_golden_set,
    search_faiss,
    strip_document_preamble,
)

BASELINE_OUTPUT_PATH: Final[Path] = RESULTS_DIR / "baseline_answers.json"

BASELINE_SYSTEM_PROMPT: Final[str] = (
    "You are a helpful pension helpdesk assistant for the Mahanadi Coalfields Pension Trust "
    "(academic demo on synthetic circulars). Answer the question using the context below and "
    "cite the source document ID (e.g., DOC01)."
)


def fixed_size_chunk(text: str, chunk_size: int = 340, overlap: int = 40) -> list[str]:
    """Split text into fixed-size character windows without preserving rule/exception boundaries."""
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


class BaselineRAGPipeline:
    """Naive RAG pipeline with no filters, no versioning, fixed chunking, and no refusal gate."""

    def __init__(self, chunk_size: int = 340, overlap: int = 40, top_k: int = 2) -> None:
        self.top_k = top_k
        self.chunks: list[Chunk] = []
        for meta in load_corpus_metadata():
            doc_id = meta["doc_id"]
            body = strip_document_preamble(load_document_text(doc_id))
            pieces = fixed_size_chunk(body, chunk_size=chunk_size, overlap=overlap)
            for idx, piece in enumerate(pieces, start=1):
                self.chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}_C{idx}",
                        doc_id=doc_id,
                        circular_no=meta["circular_no"],
                        title=meta["title"],
                        scheme=meta["scheme"],
                        effective_from=meta["effective_from"],
                        effective_to=meta["effective_to"],
                        superseded_by=meta["superseded_by"],
                        text=piece,
                    )
                )
        self.index = build_faiss_index(self.chunks)

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        """Retrieve top-k chunks globally with zero scheme or version filtering."""
        return search_faiss(question, self.chunks, self.index, top_k=self.top_k)

    def answer_question(self, question: str, scheme: str | None = None) -> dict[str, Any]:
        """Generate an answer using the naive prompt (ignores `scheme` intentionally)."""
        del scheme  # Baseline ignores user scheme metadata
        retrieved = self.retrieve(question)
        context_block = "\n\n".join(
            f"[{rc.chunk.chunk_id} | {rc.chunk.doc_id} | {rc.chunk.circular_no}]\n{rc.chunk.text}"
            for rc in retrieved
        )
        user_prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Provide a concise answer and cite the DOC ID(s)."
        )
        llm_resp = call_llm(BASELINE_SYSTEM_PROMPT, user_prompt, temperature=0.0, use_cache=True)
        answer_text = llm_resp["text"]
        citations = extract_cited_doc_ids(answer_text)
        if not citations:
            citations = sorted({rc.chunk.doc_id for rc in retrieved})

        return {
            "answer": answer_text,
            "citations": citations,
            "retrieved_chunks": [rc.to_dict() for rc in retrieved],
            "provider": llm_resp["provider"],
            "model": llm_resp["model"],
            "cached": llm_resp["cached"],
        }


def run_baseline_on_golden_set(save_path: Path = BASELINE_OUTPUT_PATH) -> list[dict[str, Any]]:
    """Run the baseline pipeline across all 30 golden questions and save JSON results."""
    pipeline = BaselineRAGPipeline()
    questions = load_golden_set()
    results: list[dict[str, Any]] = []

    for q in questions:
        out = pipeline.answer_question(q["question"], scheme=q["scheme"])
        results.append(
            {
                "q_id": q["q_id"],
                "question": q["question"],
                "scheme": q["scheme"],
                "expected_source_doc": q["expected_source_doc"],
                "reference_answer": q["reference_answer"],
                "target_cause": q["target_cause"],
                "answer": out["answer"],
                "citations": out["citations"],
                "retrieved_chunks": out["retrieved_chunks"],
                "provider": out["provider"],
                "model": out["model"],
                "synthetic_notice": "Synthetic data created for academic demonstration",
            }
        )
        print(
            f"[{q['q_id']}] target={q['target_cause']} | "
            f"retrieved={[c['chunk_id'] for c in out['retrieved_chunks']]} | "
            f"cited={out['citations']}"
        )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(results)} baseline answers to {save_path}")
    return results


if __name__ == "__main__":
    run_baseline_on_golden_set()
