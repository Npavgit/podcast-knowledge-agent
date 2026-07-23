"""
vector_store.py

Thin wrapper around a persistent ChromaDB collection: stores embedded
transcript chunks and retrieves the most relevant ones for a query.
"""

from __future__ import annotations

import uuid

import chromadb

PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "podcast_chunks"


def get_collection(persist_dir: str = PERSIST_DIR):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(COLLECTION_NAME)


def add_chunks(collection, chunks: list[dict], episode_id: str) -> None:
    """
    Store embedded chunks in the collection, tagged with the episode they
    came from and their start/end timestamps so answers can be cited.
    """
    ids = [str(uuid.uuid4()) for _ in chunks]
    embeddings = [c["embedding"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {"episode_id": episode_id, "start": c["start"], "end": c["end"]}
        for c in chunks
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )


def query(collection, query_embedding: list[float], top_k: int = 4) -> list[dict]:
    """
    Return the top_k most relevant chunks for a query embedding, each with
    its text and citation metadata.
    """
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    hits = []
    for text, meta in zip(results["documents"][0], results["metadatas"][0]):
        hits.append({"text": text, **meta})
    return hits
