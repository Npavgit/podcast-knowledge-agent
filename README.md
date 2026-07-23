# Podcast knowledge agent

Turn any podcast or voice recording into a searchable, cited knowledge base.
Ask a question in plain English and get an answer grounded in the actual
transcript, with the exact timestamp it came from.

A sample episode is bundled in so the live demo has something to query out
of the box, and the whole thing runs at **$0** - no OpenAI API key needed.

## Why

Great insights get buried inside hour-long episodes. Scrubbing through audio
to relocate a 30-second clip shouldn't be necessary. This agent transcribes,
indexes, and lets you query episodes the same way you'd query a database.

## Architecture

![Pipeline architecture](docs/pipeline_diagram.png)

1. **Audio input** – any podcast or voice recording
2. **Whisper transcription** – speech to timestamped text, runs locally, free
3. **Chunk and embed** – transcript is grouped into coherent chunks and
   vectorized with `sentence-transformers`, runs locally, free
4. **Vector store** – chunks are indexed in ChromaDB
5. **LLM question answering** – Groq's free API (Llama 3.1) retrieves
   relevant chunks and answers with citations

## Why it's free to run

- **Transcription** uses the open-source Whisper model locally, not the
  paid Whisper API.
- **Embeddings** use `sentence-transformers` (`all-MiniLM-L6-v2`) locally -
  no API call, no per-question cost, safe for a public demo.
- **The LLM** call goes to [Groq](https://console.groq.com), which has a
  genuinely free developer tier (no credit card) with generous daily limits.
- **The sample episode** is pre-indexed on first launch so visitors don't
  need to upload anything to try it.

## Setup

```bash
git clone https://github.com/<your-username>/podcast-knowledge-agent.git
cd podcast-knowledge-agent
pip install -r requirements.txt
```

Whisper needs `ffmpeg` installed on your system (only required if you plan
to upload your own audio - not needed to query the bundled sample episode):

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

Get a free Groq API key at [console.groq.com](https://console.groq.com),
then copy `.env.example` to `.env` and add it:

```bash
cp .env.example .env
```

## Usage

### Command line

```bash
# Load the bundled sample episode (also happens automatically in the web UI)
python -m src.cli seed-demo

# Ask a question over everything you've indexed
python -m src.cli ask --question "What did the guest say about pricing?"

# Transcribe and index your own episode
python -m src.cli ingest --audio episode.mp3 --episode-id ep001
```

### Web UI

```bash
python app.py
```

Opens a local Gradio interface. The sample episode loads automatically, so
you can start asking questions immediately, with a second tab for uploading
your own audio.

## Deploy your own live demo (free)

The fastest way to get a public link anyone can try, using [Hugging Face
Spaces](https://huggingface.co/spaces):

1. Create a free Hugging Face account, then click **New Space**.
2. Choose the **Gradio** SDK.
3. Push this repo to the Space (or upload `app.py`, `requirements.txt`,
   `sample_data/`, and the `src/` folder through the web UI).
4. In the Space's **Settings → Repository secrets**, add `GROQ_API_KEY`
   with your free key.
5. The Space builds automatically and gives you a public URL
   (`https://huggingface.co/spaces/<you>/podcast-knowledge-agent`) that
   anyone can open and try, no setup or cost on their end. A free CPU Space
   is enough - nothing here needs a GPU.

Streamlit Community Cloud works the same way if you'd rather rebuild the UI
in Streamlit instead of Gradio.

## Roadmap

- [ ] Speaker diarization, so quotes are attributed to the right person
- [ ] Support for batch-ingesting an entire podcast feed via RSS
- [ ] Swap in `faster-whisper` for lower-latency transcription

## Tech stack

Python, OpenAI Whisper (local), sentence-transformers, ChromaDB, Groq
(Llama 3.1), Gradio
