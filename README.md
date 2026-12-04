# PlayTube — YouTube Playlist RAG Analyser

PlayTube ingests YouTube playlists or single videos, extracts and chunks their transcripts (English, Hindi Devanagari, and Hinglish), embeds them with Google Gemini into Qdrant Cloud, and answers questions strictly grounded in the transcripts with clickable timestamp citations synced to an embedded YouTube player.

## Architecture

```mermaid
flowchart TD
    UI["Vanilla HTML/CSS/JS UI + YouTube IFrame Player"]
    API["FastAPI Backend (app/main.py)"]
    Ingest["Ingestion Manager (Background Job + Workers)"]
    YT["YouTube Service (yt-dlp + youtube-transcript-api)"]
    Chunk["Unicode-Safe Chunker (40-60s windows, 10s overlap)"]
    Embed["Gemini Embeddings (gemini-embedding-001 + L2 Norm)"]
    Qdrant["Qdrant Cloud (Collection: play_tube)"]
    Groq["Groq LLM (Query Rewrite + Grounded Answer)"]

    UI -->|"POST /api/playlists/ingest & Poll /api/jobs/{id}"| API
    API --> Ingest
    Ingest --> YT
    YT --> Chunk
    Chunk --> Embed
    Embed -->|"Upsert UUID5 points"| Qdrant
    UI -->|"POST /api/chat"| API
    API -->|"Follow-up rewrite"| Groq
    API -->|"RETRIEVAL_QUERY"| Embed
    Embed -->|"Filtered Cosine search"| Qdrant
    Qdrant -->|"Relevant excerpts"| Groq
    Groq -->|"Grounded answer + [S1] citations"| UI
```

## Setup

### 1. Create External Accounts & Keys

1. **Qdrant Cloud**:
   - Create a free-tier cluster named `PLAY_TUBE` in the [Qdrant Cloud](https://cloud.qdrant.io/) dashboard.
   - Copy the cluster **URL** (`QDRANT_URL`) and generate an **API key** (`QDRANT_API_KEY`).
   - PlayTube automatically verifies/creates the `play_tube` collection (Cosine distance, vector size = `EMBED_DIM`) and keyword payload indexes (`playlist_id`, `video_id`) on startup and ingestion.
2. **Google Gemini API Key**:
   - Generate a key in [Google AI Studio](https://aistudio.google.com/apikey).
   - Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`, both are accepted) in `.env`.
3. **Groq API Key**:
   - Generate a key in the [Groq Console](https://console.groq.com/keys).
   - Set `GROQ_API_KEY` in `.env`.

### 2. Install Dependencies

Managed with `uv` (Python 3.12+):

```bash
uv add google-genai qdrant-client groq yt-dlp youtube-transcript-api pydantic-settings fastapi "uvicorn[standard]"
uv add --dev pytest httpx ruff
```

### 3. Configure `.env`

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Environment variables:

- `GROQ_API_KEY` (required)
- `GROQ_MODEL` (default `llama-3.3-70b-versatile`)
- `GEMINI_API_KEY` or `GOOGLE_API_KEY` (required)
- `GEMINI_EMBED_MODEL` (default `gemini-embedding-001`)
- `EMBED_DIM` (default `768`, up to `3072`; vectors < 3072 are L2-normalized automatically)
- `QDRANT_URL` (required)
- `QDRANT_API_KEY` (required)
- `QDRANT_COLLECTION` (default `play_tube`)
- `MAX_PLAYLIST_VIDEOS` (default `50`)
- `INGEST_CONCURRENCY` (default `3`)
- `RELEVANCE_THRESHOLD` (default `0.35`)

The server fails fast at startup if any required credential is missing.

## Running the App

```bash
uv run uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000> in your browser.

## Running Tests & Linting

```bash
uv run pytest
uv run ruff check .
```

All unit tests mock YouTube, Gemini, Qdrant, and Groq—no live network calls are made during tests.

## Design Decisions

- **API Key Alias (`GEMINI_API_KEY` / `GOOGLE_API_KEY`)**: Both env var names map to `Settings.gemini_api_key` so existing Google SDK setups work without duplication.
- **Unicode-Safe Chunking**: Word counts use `str.split()` instead of `\w+` regexes so Devanagari matras and combining marks are never split into artificial tokens.
- **Idempotent Upserts**: Each chunk uses `uuid5(NAMESPACE, f"{video_id}:{chunk_index}")` as its Qdrant point ID; re-ingesting skips already-indexed videos unless `force=true` (which deletes stale chunks for that video first).
- **Strict Grounding & Thresholding**: If no retrieved chunk meets `RELEVANCE_THRESHOLD`, PlayTube returns a "not found in this playlist" message in the question's language/script without invoking Groq.
- **XSS-Safe UI**: Model responses are parsed into DOM elements (`textContent`, `<strong>`, `<ul>`, `<ol>`, and `<button>` citation chips) with zero `innerHTML` injection.

## Known Limitations

- **In-Memory Job State**: Ingestion job progress (`GET /api/jobs/{job_id}`) lives in process memory; restarting the server clears historical job progress (vectors remain persisted in Qdrant).
- **YouTube Transcript Availability**: Videos with captions disabled, private/deleted videos, or age/bot restrictions are skipped and reported in the job summary rather than transcribed via audio STT.
- **Free-Tier Rate Limits**: Large playlists (up to `MAX_PLAYLIST_VIDEOS=50`) may hit YouTube IP rate limits or Gemini free-tier RPM limits; exponential backoff handles transient 429s automatically.
- **No Auth / Single-Tenant**: Designed for local/single-team use without user authentication; CORS is disabled by default.

## How to Test Manually

Start the server (`uv run uvicorn app.main:app --reload`) and open `http://127.0.0.1:8000`:

1. **English Playlist** (e.g., an English Python/AI tutorial playlist):
   - Paste the playlist URL and click **Index playlist**.
   - Verify the progress bar updates and the playlist appears in the **Indexed playlist** dropdown.
   - Ask: *"Summarize the main concepts covered in this playlist."*
   - Verify the answer is in English with `[S1]` citation chips; click one and confirm the embedded player jumps to that exact video and second.
   - Re-index the same URL (without `force`) and confirm videos are skipped as already indexed and chunk counts do not duplicate.
2. **Hindi (Devanagari) Playlist** (e.g., a Hindi coding or educational playlist with `hi` captions):
   - Index the playlist and check the language badge (`hi`) in **Playlist Videos**.
   - Ask in Devanagari: *"इस प्लेलिस्ट में मुख्य विषय क्या समझाए गए हैं?"*
   - Verify Devanagari renders cleanly (`Noto Sans Devanagari`) and the answer replies in Hindi Devanagari with working timestamp citations.
3. **Hinglish Playlist** (e.g., an Indian tech/finance playlist spoken in Hinglish):
   - Index the playlist.
   - Ask in Hinglish: *"Is playlist mein sabse important point kya bataya gaya hai?"*
   - Verify the reply is in Hinglish (Latin script) grounded in the transcript with clickable timestamps.
   - Ask an out-of-scope question (e.g., *"What is the recipe for chocolate cake?"*) and confirm an honest not-found response is returned without hallucination.
