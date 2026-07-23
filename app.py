"""
app.py

A minimal Gradio UI so anyone can try the podcast knowledge agent without
touching the command line.

On first launch, it auto-loads a small pre-written sample episode
(sample_data/demo_episode.json) so visitors can ask questions immediately,
with zero setup and zero cost - embeddings run locally, and the LLM call
uses Groq's free tier. Visitors can also upload their own audio to index
alongside it.

Run locally:
    python app.py

Deploy for free on Hugging Face Spaces (Gradio SDK) - see README.md.
"""

from __future__ import annotations

import json
import pathlib

import gradio as gr
from dotenv import load_dotenv

from src import chunk_embed, qa, transcribe, vector_store

load_dotenv()

collection = vector_store.get_collection()

SAMPLE_EPISODE_PATH = pathlib.Path(__file__).parent / "sample_data" / "demo_episode.json"


def seed_demo_episode_if_empty() -> None:
    """Load the bundled sample episode once, if the store is empty."""
    if collection.count() > 0:
        return

    with open(SAMPLE_EPISODE_PATH) as f:
        data = json.load(f)

    chunks = chunk_embed.group_segments_into_chunks(data["segments"])
    chunks = chunk_embed.embed_chunks(chunks)
    vector_store.add_chunks(collection, chunks, episode_id=data["episode_id"])


def ingest(audio_path: str, episode_id: str, model_size: str) -> str:
    if not audio_path:
        return "Upload an audio file first."
    if not episode_id:
        return "Give this episode an ID (e.g. 'ep001')."

    segments = transcribe.transcribe_audio(audio_path, model_size=model_size)
    chunks = chunk_embed.group_segments_into_chunks(segments)
    chunks = chunk_embed.embed_chunks(chunks)
    vector_store.add_chunks(collection, chunks, episode_id=episode_id)

    return f"Indexed {len(chunks)} chunks from '{episode_id}'. Switch to the Ask tab."


def ask(question: str) -> str:
    if not question:
        return "Ask a question first."

    result = qa.answer_question(question, collection)
    citations = ", ".join(
        f"{int(c['start'] // 60)}:{int(c['start'] % 60):02d}"
        for c in result["citations"]
    )
    return f"{result['answer']}\n\nCited at: {citations}"


seed_demo_episode_if_empty()

with gr.Blocks(title="Podcast knowledge agent") as demo:
    gr.Markdown(
        "# Podcast knowledge agent\n"
        "Turn a podcast episode into a searchable, cited knowledge base. "
        "A sample episode ('Shipping AI agents in production') is already "
        "loaded, so you can ask a question right away - try *'What did the "
        "guest say about pricing?'* or *'How long did onboarding take?'*"
    )

    with gr.Tab("Ask a question"):
        question_input = gr.Textbox(
            label="Your question", placeholder="What did the guest say about pricing?"
        )
        ask_button = gr.Button("Ask")
        answer_output = gr.Textbox(label="Answer", interactive=False, lines=6)
        ask_button.click(ask, inputs=question_input, outputs=answer_output)

    with gr.Tab("Add your own episode"):
        audio_input = gr.Audio(type="filepath", label="Podcast audio file")
        episode_id_input = gr.Textbox(label="Episode ID", placeholder="ep001")
        model_size_input = gr.Dropdown(
            ["tiny", "base", "small"], value="base", label="Whisper model size"
        )
        ingest_button = gr.Button("Transcribe and index")
        ingest_output = gr.Textbox(label="Status", interactive=False)
        ingest_button.click(
            ingest,
            inputs=[audio_input, episode_id_input, model_size_input],
            outputs=ingest_output,
        )


if __name__ == "__main__":
    demo.launch()
