"""
embeddings.py

Local, free embedding backend using sentence-transformers. Runs on CPU,
needs no API key, and has no per-call cost. Unlike a hosted embedding API,
this is safe to run on every visitor's question in a public demo without
worrying about usage bills.
"""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    # Cached so the model loads once per process, not once per call.
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = _get_model()
    return model.encode(texts, convert_to_numpy=True).tolist()
