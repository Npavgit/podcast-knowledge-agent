"""
cli.py

Command-line entry point:

    python -m src.cli ingest --audio episode.mp3 --episode-id ep001
    python -m src.cli ask --question "What did the guest say about pricing?"
"""

from __future__ import annotations

import argparse
import json
import pathlib

from dotenv import load_dotenv

from . import chunk_embed, qa, transcribe, vector_store

load_dotenv()

SAMPLE_EPISODE_PATH = (
    pathlib.Path(__file__).parent.parent / "sample_data" / "demo_episode.json"
)


def run_ingest(audio_path: str, episode_id: str, model_size: str) -> None:
    print(f"Transcribing {audio_path} with Whisper ({model_size}) ...")
    segments = transcribe.transcribe_audio(audio_path, model_size=model_size)

    print(f"Grouping {len(segments)} segments into chunks ...")
    chunks = chunk_embed.group_segments_into_chunks(segments)

    print(f"Embedding {len(chunks)} chunks ...")
    chunks = chunk_embed.embed_chunks(chunks)

    collection = vector_store.get_collection()
    vector_store.add_chunks(collection, chunks, episode_id=episode_id)
    print(f"Stored {len(chunks)} chunks for episode '{episode_id}'.")


def run_seed_demo() -> None:
    with open(SAMPLE_EPISODE_PATH) as f:
        data = json.load(f)

    chunks = chunk_embed.group_segments_into_chunks(data["segments"])
    chunks = chunk_embed.embed_chunks(chunks)

    collection = vector_store.get_collection()
    vector_store.add_chunks(collection, chunks, episode_id=data["episode_id"])
    print(f"Seeded demo episode with {len(chunks)} chunks.")


def run_ask(question: str) -> None:
    collection = vector_store.get_collection()
    result = qa.answer_question(question, collection)

    print("\nAnswer:\n" + result["answer"])
    print("\nSources:")
    for hit in result["citations"]:
        timestamp = f"{int(hit['start'] // 60)}:{int(hit['start'] % 60):02d}"
        print(f"  - episode {hit['episode_id']} at {timestamp}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Podcast knowledge agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Transcribe and index an episode")
    ingest_parser.add_argument("--audio", required=True, help="Path to audio file")
    ingest_parser.add_argument("--episode-id", required=True, help="Identifier for this episode")
    ingest_parser.add_argument("--model-size", default="base", help="Whisper model size")

    ask_parser = subparsers.add_parser("ask", help="Ask a question over indexed episodes")
    ask_parser.add_argument("--question", required=True, help="Your question")

    subparsers.add_parser("seed-demo", help="Load the bundled sample episode")

    args = parser.parse_args()

    if args.command == "ingest":
        run_ingest(args.audio, args.episode_id, args.model_size)
    elif args.command == "ask":
        run_ask(args.question)
    elif args.command == "seed-demo":
        run_seed_demo()


if __name__ == "__main__":
    main()
