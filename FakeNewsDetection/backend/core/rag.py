"""Lightweight RAG (FAISS + sentence-transformers) helper.

Loads plain `.txt` files from `backend/rag_docs/` and exposes
`retrieve(query, k=3)` returning source metadata and excerpts.
Falls back gracefully when dependencies or documents are missing.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("fake-news-rag")

_embedder = None
_faiss_index = None
_chunk_texts: List[str] = []
_chunk_metadata: List[Dict[str, str]] = []
_docs_indexed = False

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def _get_embedder():
    global _embedder

    if _embedder is not None:
        return _embedder

    try:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBEDDING_MODEL)
        return _embedder
    except Exception:
        logger.exception("Embedding model unavailable; RAG disabled.")
        return None


def _load_documents(docs_dir: str) -> List[Tuple[str, str]]:
    docs: List[Tuple[str, str]] = []
    if not os.path.exists(docs_dir):
        return docs

    for fname in os.listdir(docs_dir):
        if not fname.lower().endswith(".txt"):
            continue

        path = os.path.join(docs_dir, fname)
        try:
            with open(path, "r", encoding="utf-8") as file:
                content = file.read().strip()
        except Exception:
            logger.exception("Failed to read rag doc: %s", path)
            continue

        if content:
            docs.append((fname, content))

    return docs


def _split_text(text: str) -> List[str]:
    if len(text) <= CHUNK_SIZE:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)

    return [chunk for chunk in chunks if chunk]


def init_vectorstore(docs_dir: Optional[str] = None) -> None:
    """Build a FAISS index from documents in `docs_dir`."""
    global _faiss_index, _chunk_texts, _chunk_metadata, _docs_indexed

    if _docs_indexed:
        return

    embedder = _get_embedder()
    if embedder is None:
        return

    try:
        import faiss
    except Exception:
        logger.exception("FAISS not available; RAG disabled.")
        return

    docs_dir = docs_dir or os.path.join(os.path.dirname(__file__), "..", "rag_docs")
    docs = _load_documents(docs_dir)
    if not docs:
        logger.info("No RAG documents found in %s", docs_dir)
        return

    texts: List[str] = []
    metadata: List[Dict[str, str]] = []

    for source_name, content in docs:
        for chunk_index, chunk in enumerate(_split_text(content)):
            texts.append(chunk)
            metadata.append({"source": source_name, "chunk": str(chunk_index)})

    if not texts:
        return

    try:
        vectors = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        vectors = np.asarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vectors)

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        _faiss_index = index
        _chunk_texts = texts
        _chunk_metadata = metadata
        _docs_indexed = True
        logger.info("RAG vectorstore initialized with %d chunks", len(texts))
    except Exception:
        logger.exception("Failed to build RAG vectorstore; RAG disabled.")
        _faiss_index = None
        _chunk_texts = []
        _chunk_metadata = []
        _docs_indexed = False


def retrieve(query: str, k: int = 3) -> List[Dict[str, float]]:
    """Return top-k retrieved documents with similarity scores."""
    if not query:
        return []

    if _faiss_index is None:
        init_vectorstore()

    if _faiss_index is None or not _chunk_texts:
        return []

    embedder = _get_embedder()
    if embedder is None:
        return []

    try:
        query_vector = embedder.encode([query], convert_to_numpy=True, show_progress_bar=False)
        query_vector = np.asarray(query_vector, dtype=np.float32)
        import faiss

        faiss.normalize_L2(query_vector)

        limit = min(max(k, 1), len(_chunk_texts))
        scores, indices = _faiss_index.search(query_vector, limit)

        formatted: List[Dict[str, float]] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0 or index >= len(_chunk_texts):
                continue

            content = _chunk_texts[index]
            metadata = _chunk_metadata[index]
            formatted.append(
                {
                    "source": metadata.get("source", "unknown"),
                    "score": float(score),
                    "excerpt": (content[:400] + "...") if len(content) > 400 else content,
                }
            )

        return formatted
    except Exception:
        logger.exception("RAG retrieval failed")
        return []
