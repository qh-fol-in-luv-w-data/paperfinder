"""Semantic reranking of candidates before LLM judging (the counterpart of Asta's Cohere rerank step).

Retrieval channels (OpenAlex, arXiv) are lexical, so long natural-language requests often
rank the right papers below the judge budget. A small local embedding model (BAAI/bge-small-en-v1.5, CPU)
scores every candidate by cosine similarity between the request and title + abstract; the judge then sees the
semantically closest candidates first. Runs locally: no API calls, no LLM quota.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

from .models import Paper

log = logging.getLogger(__name__)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge retrieval instruction


class EmbeddingReranker:
    def __init__(self, model_path: str | Path, batch_size: int = 64, encoder=None, max_seq_length: int = 256):
        self.model_path = str(model_path)
        self.batch_size = batch_size
        self._model = encoder              # injectable for tests: any object with encode(texts, ...) -> ndarray
        self.max_seq_length = max_seq_length   # title + start of abstract; 256 tokens ~2x faster than 512
        self._lock = threading.Lock()
        self._cache: dict[str, np.ndarray] = {}     # paper key -> normalized embedding

    def _encoder(self):
        with self._lock:
            if self._model is None:
                t0 = time.time()
                import torch
                from sentence_transformers import SentenceTransformer
                # Apple-silicon GPU when available: 300 candidates in ~2 s (vs ~9 s on CPU), measured 2026-11-30.
                device = "mps" if torch.backends.mps.is_available() else "cpu"
                self._model = SentenceTransformer(self.model_path, device=device)
                self._model.max_seq_length = self.max_seq_length
                log.info("loaded reranker %s on %s in %.1fs", self.model_path, device, time.time() - t0)
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        m = self._encoder()
        v = np.asarray(m.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False),
                       dtype=np.float32)
        return v.reshape(len(texts), -1)

    @staticmethod
    def doc_text(p: Paper) -> str:
        return f"{p.title}. {p.abstract or ' '.join(p.snippets[:2])}"[:1200]

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode([QUERY_PREFIX + query])[0]

    def scores(self, query: str, papers: list[Paper]) -> list[float]:
        """Cosine similarity of each paper to the query (embeddings cached per paper key)."""
        if not papers:
            return []
        missing = [p for p in papers if p.key not in self._cache]
        if missing:
            for p, v in zip(missing, self._encode([self.doc_text(p) for p in missing])):
                self._cache[p.key] = v
        q = self._encode([QUERY_PREFIX + query])[0]
        return [float(self._cache[p.key] @ q) for p in papers]


def make_reranker(settings):
    """Reranker if enabled and the model is present locally, else None (falls back to retrieval order)."""
    mode = settings.rerank
    path = Path(settings.rerank_model)
    if mode == "0" or (mode == "auto" and not path.exists()):
        return None
    if not path.exists():
        raise FileNotFoundError(f"reranker model not found at {path}")
    return EmbeddingReranker(path)
