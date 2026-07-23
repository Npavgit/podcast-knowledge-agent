"""
transcribe.py

Wraps OpenAI's Whisper model to turn a raw audio file into timestamped
transcript segments. Segments are the unit the rest of the pipeline
(chunking, embedding, retrieval) builds on top of.
"""

from __future__ import annotations

import whisper


def transcribe_audio(audio_path: str, model_size: str = "base") -> list[dict]:
    """
    Transcribe an audio file and return timestamped segments.

    Args:
        audio_path: Path to an audio file (mp3, wav, m4a, etc).
        model_size: Whisper model size ("tiny", "base", "small", "medium", "large").
                    Larger models are more accurate but slower and heavier.

    Returns:
        A list of segments, each shaped like:
        {"start": float, "end": float, "text": str}
    """
    model = whisper.load_model(model_size)
    result = model.transcribe(audio_path, verbose=False)

    segments = [
        {
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "text": seg["text"].strip(),
        }
        for seg in result["segments"]
    ]
    return segments
