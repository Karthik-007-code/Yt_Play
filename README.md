# PlayTube

Watch YouTube videos and playlists in a private workspace. When readable
captions are available, ask questions about them and jump to timestamps in the
embedded player. Videos can still be watched when captions cannot be retrieved.

## Run locally

Requires Python 3.12+, `uv`, and your own Qdrant Cloud, Google Gemini, and Groq
credentials. The project uses its existing Python dependencies and lockfile.

```sh
uv sync --locked
cp -n .env.example .env
# Set your provider credentials in .env, without committing the file.
uv run uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>, choose **Open workspace**, and create an account.
The landing page is at `/` and the workspace is at `/workspace`. Paste a video
or playlist link to start. A watch URL that includes a playlist still adds the
individual video; use a `/playlist?list=…` link to add the whole playlist.

Provider settings: `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `GROQ_API_KEY`,
`QDRANT_URL`, and `QDRANT_API_KEY` are required. Other settings, including model
names, Qdrant collection and embedding size, are in `.env.example`.

## How private workspaces work

- Each account has one private workspace. A server-issued, expiring session
  identifies it; request bodies cannot choose or override the workspace.
- SQLite persists accounts, hashed passwords, session digests, and the separate
  video catalog. Playlist/video listing, deletion, and job polling are scoped to
  the signed-in workspace. Background job progress is in memory.
- Qdrant stores transcript chunks. A required workspace filter scopes reads and
  deletes. Point IDs include workspace, playlist, video, and chunk index, so
  adding the same video to two playlists or accounts won't overwrite either one.
- When captions are unavailable, PlayTube stores the video as watch-only and
  doesn't generate an answer from it. If YouTube blocks embedding or the video
  itself is unavailable, use **Watch on YouTube**. No audio transcription is
  attempted. Gemini embeds readable captions; Groq answers using those captions.

### Existing single-workspace data

Legacy vectors without a workspace are deliberately excluded and left untouched.
Create your account and re-add videos/playlists to populate it. If you prefer a
completely separate collection, set `QDRANT_COLLECTION=play_tube_v2` before adding
anything. Don't automatically assign old vectors to the first user. Use the same
`EMBED_DIM` as the collection, or start with a fresh collection when changing it.
Back up the SQLite database and retain it alongside the matching Qdrant collection.

### Deployment limits

Run **one app worker** and store `WORKSPACE_DB_PATH` on a private persistent
volume with backups; mapped jobs and update locks are process-local. Use HTTPS
and `SESSION_SECURE=true`; preserve the public origin through your trusted
reverse proxy. Keep provider keys server-side. Set `ALLOW_SIGNUP=false` after
creating accounts if you want private access only. Before publicly opening
signup, add rate limits for login, signup, and ingestion at your proxy and add
per-workspace quotas. Teams, invites, and password recovery are not implemented.

## Test

```sh
uv run pytest
uv run ruff check .
node --check static/app.js
```

Tests use temporary SQLite, in-memory Qdrant, and mocked YouTube, Gemini, and
Groq. For a live check with your credentials, try a public video with captions
and one without. In the first, ask a question and click a timestamp. In the second,
verify the player still loads and the app explains why chat is unavailable. Try
a second account in a private window: it should start with an empty library.
