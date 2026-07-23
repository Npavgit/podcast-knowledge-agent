"""
chunk_embed.py

Groups raw Whisper segments into larger, semantically coherent chunks
(so retrieval returns useful context instead of single sentences), and
embeds each chunk locally with sentence-transformers - free, no API key,
no per-call cost.
"""

from __future__ import annotations

from .embeddings import embed_texts


def group_segments_into_chunks(
    segments: list[dict],
    max_chars: int = 800,
    max_gap_seconds: float = 2.0,
) -> list[dict]:
    """
    Merge consecutive Whisper segments into larger chunks.

    A new chunk starts whenever adding the next segment would exceed
    max_chars, or when there's a long silence (max_gap_seconds) between
    segments, since that usually marks a topic change.

    Returns a list of:
        {"start": float, "end": float, "text": str}
    """
    chunks: list[dict] = []
    current: dict | None = None

    for seg in segments:
        if current is None:
            current = {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
            continue

        gap = seg["start"] - current["end"]
        would_overflow = len(current["text"]) + len(seg["text"]) > max_chars

        if gap > max_gap_seconds or would_overflow:
            chunks.append(current)
            current = {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
        else:
            current["end"] = seg["end"]
            current["text"] += " " + seg["text"]

    if current is not None:
        chunks.append(current)

    return chunks


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Attach an embedding vector to each chunk using the local, free
    embedding model. Returns the same chunks with an added "embedding" key.
    """
    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts)

    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector

    return chunks
