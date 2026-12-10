"""Shared utilities for Part B synthetic RAG pipelines and evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import faiss
import numpy as np
import requests
from dotenv import load_dotenv
from fastembed import TextEmbedding

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent.parent
PART_B_DIR: Final[Path] = PROJECT_ROOT / "part_b_demo"
CORPUS_DIR: Final[Path] = PART_B_DIR / "corpus"
QUESTIONS_DIR: Final[Path] = PART_B_DIR / "questions"
RESULTS_DIR: Final[Path] = PART_B_DIR / "results"
CACHE_PATH: Final[Path] = RESULTS_DIR / "llm_cache.json"

EMBEDDING_MODEL_NAME: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL: Final[str] = "gemini-3.5-flash-lite"
DEFAULT_OLLAMA_MODEL: Final[str] = "llama3.2:3b"
MIN_GEMINI_INTERVAL_SEC: Final[float] = 12.2

_EMBEDDER: TextEmbedding | None = None
_LAST_GEMINI_CALL_TS: float = 0.0


@dataclass(frozen=True)
class Chunk:
    """Single indexed text chunk with provenance metadata."""

    chunk_id: str
    doc_id: str
    circular_no: str
    title: str
    scheme: str
    effective_from: str
    effective_to: str
    superseded_by: str
    text: str


@dataclass
class RetrievedChunk:
    """Chunk paired with similarity score from FAISS."""

    chunk: Chunk
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self.chunk),
            "score": round(float(self.score), 4),
        }


def load_env() -> None:
    """Load local environment variables from .env if present."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def get_embedder() -> TextEmbedding:
    """Return a cached fastembed TextEmbedding instance for all-MiniLM-L6-v2."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = TextEmbedding(model_name=EMBEDDING_MODEL_NAME)
    return _EMBEDDER


def embed_texts(texts: list[str]) -> np.ndarray:
    """Compute L2-normalized float32 embeddings for a list of strings."""
    embedder = get_embedder()
    vectors = np.array(list(embedder.embed(texts)), dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def load_corpus_metadata() -> list[dict[str, str]]:
    """Load synthetic circular metadata rows from corpus/metadata.csv."""
    with (CORPUS_DIR / "metadata.csv").open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_document_text(doc_id: str) -> str:
    """Load circular body text, stripping the top synthetic banner if requested."""
    raw = (CORPUS_DIR / f"{doc_id}.txt").read_text(encoding="utf-8").strip()
    return raw


def strip_document_preamble(raw_text: str) -> str:
    """Return circular text without the top synthetic disclaimer and metadata header block."""
    marker = "\n1. "
    idx = raw_text.find(marker)
    if idx != -1:
        return raw_text[idx + 1 :].strip()
    return raw_text


def load_golden_set() -> list[dict[str, str]]:
    """Load the 30 synthetic golden evaluation questions."""
    with (QUESTIONS_DIR / "golden_set.csv").open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_faiss_index(chunks: list[Chunk]) -> faiss.IndexFlatIP:
    """Build an inner-product FAISS index over normalized chunk embeddings."""
    vectors = embed_texts([c.text for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def search_faiss(
    query: str,
    chunks: list[Chunk],
    index: faiss.IndexFlatIP,
    top_k: int = 3,
    allowed_indices: list[int] | None = None,
) -> list[RetrievedChunk]:
    """Search FAISS index, optionally restricting candidates to `allowed_indices`."""
    q_vec = embed_texts([query])
    if allowed_indices is None:
        k = min(top_k, len(chunks))
        scores, ids = index.search(q_vec, k)
        return [
            RetrievedChunk(chunk=chunks[int(idx)], score=float(score))
            for idx, score in zip(ids[0], scores[0])
            if idx >= 0
        ]

    if not allowed_indices:
        return []

    # Score strictly within the metadata-filtered subset (hard pre-filter)
    sub_chunks = [chunks[i] for i in allowed_indices]
    sub_vecs = embed_texts([c.text for c in sub_chunks])
    sims = (sub_vecs @ q_vec[0]).tolist()
    ranked = sorted(zip(sub_chunks, sims), key=lambda pair: pair[1], reverse=True)[:top_k]
    return [RetrievedChunk(chunk=c, score=float(s)) for c, s in ranked]


def _load_cache() -> dict[str, str]:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_cache(cache: dict[str, str]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def get_llm_config() -> tuple[str, str]:
    """Resolve active LLM provider and model from environment variables."""
    load_env()
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider == "ollama":
        model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip()
        return "ollama", model
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    return "gemini", model


def has_llm_credentials() -> bool:
    """Return True if Gemini API key is configured or Ollama is selected and reachable."""
    provider, _ = get_llm_config()
    if provider == "ollama":
        return True
    load_env()
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Call configured LLM (Gemini or Ollama) at temperature 0 with SHA-256 disk caching."""
    provider, model = get_llm_config()
    cache_payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "temperature": temperature,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        },
        sort_keys=True,
    )
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()

    cache = _load_cache()
    if use_cache and cache_key in cache:
        return {"text": cache[cache_key], "provider": provider, "model": model, "cached": True}

    if provider == "ollama":
        text = _call_ollama(model, system_prompt, user_prompt, temperature)
    else:
        text = _call_gemini(model, system_prompt, user_prompt, temperature)

    if use_cache:
        cache[cache_key] = text
        _save_cache(cache)

    return {"text": text, "provider": provider, "model": model, "cached": False}


def _call_gemini(model: str, system_prompt: str, user_prompt: str, temperature: float) -> str:
    global _LAST_GEMINI_CALL_TS
    load_env()
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set in .env or environment variables. "
            "Add GEMINI_API_KEY=<your_key> to .env (never commit .env)."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    last_err: Exception | None = None
    for attempt in range(6):
        elapsed = time.monotonic() - _LAST_GEMINI_CALL_TS
        if elapsed < MIN_GEMINI_INTERVAL_SEC:
            time.sleep(MIN_GEMINI_INTERVAL_SEC - elapsed)
        try:
            _LAST_GEMINI_CALL_TS = time.monotonic()
            response = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
            return (response.text or "").strip()
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if "429" in msg or "rate" in msg or "quota" in msg or "503" in msg or "resource_exhausted" in msg:
                wait_s = min(30, 5 * (attempt + 1))
                time.sleep(wait_s)
                _LAST_GEMINI_CALL_TS = time.monotonic()
                continue
            raise
    raise RuntimeError(f"Gemini API failed after retries: {last_err}")


def _call_ollama(model: str, system_prompt: str, user_prompt: str, temperature: float) -> str:
    resp = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"].strip()


def extract_cited_doc_ids(answer_text: str) -> list[str]:
    """Extract referenced DOCxx identifiers from generated answer text."""
    return sorted(set(re.findall(r"\bDOC\d{2}\b", answer_text.upper())))
