"""
qa.py

Answers natural-language questions over the indexed transcript chunks,
citing the timestamp each part of the answer came from.

The LLM call goes to Groq's free API (OpenAI SDK-compatible, no cost on
the free tier) instead of a paid model, and retrieval uses the local
embedding model - so answering a question costs nothing.
"""

from __future__ import annotations

import os

from openai import OpenAI

from . import vector_store
from .embeddings import embed_texts

# Free on Groq's developer tier - no credit card required.
# See https://console.groq.com for current free-tier models.
CHAT_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = (
    "You are a podcast research assistant. Answer the question using ONLY "
    "the provided transcript excerpts. If the excerpts don't contain the "
    "answer, say so plainly instead of guessing. After your answer, list the "
    "timestamp(s) of the excerpt(s) you used."
)


def _format_context(hits: list[dict]) -> str:
    blocks = []
    for hit in hits:
        timestamp = f"{int(hit['start'] // 60)}:{int(hit['start'] % 60):02d}"
        blocks.append(f"[{timestamp}] {hit['text']}")
    return "\n\n".join(blocks)


def _get_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
    )


def answer_question(
    question: str,
    collection,
    client: OpenAI | None = None,
    top_k: int = 4,
) -> dict:
    """
    Retrieve relevant chunks for the question and generate a cited answer.

    Returns:
        {"answer": str, "citations": list[dict]}
    """
    client = client or _get_client()

    query_embedding = embed_texts([question])[0]
    hits = vector_store.query(collection, query_embedding, top_k=top_k)
    context = _format_context(hits)

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Transcript excerpts:\n\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.2,
    )

    return {
        "answer": response.choices[0].message.content,
        "citations": hits,
    }
