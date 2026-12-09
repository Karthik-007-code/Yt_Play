# PlayTube

Watch YouTube videos and playlists in a private workspace. When readable
captions are available, ask questions about them and jump to timestamps in the
embedded player. Videos can still be watched when captions cannot be retrieved.

## Run locally

Requires Python 3.12+, `uv`, and your own Qdrant Cloud, Google Gemini, and Groq
credentials. Requests was already in the lockfile and is now a direct dependency
so the YouTube transcript client can set socket timeouts.

```sh
uv sync --locked
cp -n .env.example .env
# Set your provider credentials in .env, without committing the file.
uv run uvicorn app.main:app --reload --no-proxy-headers
```

Open <http://127.0.0.1:8000>, choose **Open workspace**, and create an account.
The landing page is at `/` and the workspace is at `/workspace`. Paste a video
or playlist link to start. A watch URL that includes a playlist still adds the
individual video; use a `/playlist?list=…` link to add the whole playlist.

Provider settings: `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `GROQ_API_KEY`,
`QDRANT_URL`, and `QDRANT_API_KEY` are required for AI readiness. Other settings, including model
names, Qdrant collection and embedding size, are in `.env.example`.

## How private workspaces work

- Each account has one private workspace. A server-issued, expiring session
  identifies it; request bodies cannot choose or override the workspace.
- SQLite persists accounts, hashed passwords, session digests, and the separate
  video catalog. Playlist/video listing, deletion, and job polling are scoped to
  the signed-in workspace. SQLite holds durable job admission and outcome records.
  Detailed progress lives in the running process.
- Qdrant stores transcript chunks. A required workspace filter scopes reads and
  deletes. Point IDs include workspace, playlist, video, chunk index, and
  generation. SQLite publishes a replacement only after Qdrant verifies its
  chunk count. Retired generations are cleaned up asynchronously.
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

## Reliability controls

Each route uses one SQLite sliding-window policy. Private routes resolve their
tenant from the session. Login and signup use the client address.

| Operation | Starting request limit |
|---|---|
| Login | 5 per minute per IP |
| Signup | 3 per 10 minutes per IP |
| Chat | 20 per minute per tenant |
| Start import | 5 per minute per tenant |
| Delete playlist | 10 per minute per tenant |
| Poll jobs | 120 per minute per tenant |
| Other authenticated workspace APIs | 120 per minute per tenant |

Dedicated policies replace the general bucket, giving the 1.2-second frontend
job poll its own allowance. Logout remains available for session revocation.
`X-RateLimit-Reset` is the rounded-up Unix timestamp in UTC seconds when the
oldest counted request expires. `Retry-After` on rate-limit responses is the
rounded-up number of seconds to that time. Configuration defaults are starting
policies, with no implied throughput guarantee.

`GET /api/usage` reports tenant-only limits, consumed and reserved units,
remaining capacity, and reset timestamps. Daily defaults are 100 questions,
10 accepted imports, and 100 submitted videos, resetting at 00:00 UTC. Storage
defaults are 20 playlists and 200 video placements. Each tenant can have two
queued or running imports. The existing maximum videos per job still applies.

Accepted questions and accepted jobs count even if a provider fails.
Metadata work starts with a bounded video reservation. When the catalog save
succeeds, each distinct submitted video in the playlist counts once, including
already indexed, watch-only, and forced-refresh videos. Jobs that stop before
the save release unused video reservations. Reservations stay on their UTC
admission day. Catalog limits and usage updates commit together.

An optional `Idempotency-Key` on `POST /api/playlists/ingest` replays the same
tenant's accepted job for the same normalized link, force flag and requested
video cap. A changed payload with the same key yields HTTP 409. The default key
lifetime is 24 hours, with active operations protected until they finish. A
replay still passes the route's rate limiter. Replaying an interrupted job
returns the original ID and polling reports that it was interrupted. A new
deliberate attempt needs a fresh key.

## Health and job operations

- `/api/health/live` answers without probing dependencies.
- `/api/health/ready` checks SQLite write access and Qdrant collection dimension
  and cosine distance, all four keyword indexes, and synthetic filtered counts. Gemini and Groq are checked for configuration only.
  Required failures return 503. The default check deadline is 3 seconds and
  the default result cache is 15 seconds. A slow startup collection check can
  continue in the background while the health endpoints respond.
- `/api/health` retains `status` and `keys_configured` for the original frontend. The
  readiness endpoint reports dependency status without internal identifiers.
- Library and browser playback can still work during AI outages. A provider
  with configured credentials may still fail actual inference.
- The process bounds running jobs with `INGEST_CONCURRENCY`, queued jobs with
  `MAX_GLOBAL_QUEUED_JOBS` (50), and retained detailed terminal records with
  `MAX_RETAINED_JOBS` (1,000). Completed, failed and cancelled job details
  expire after 24 hours by default. Lightweight replay records can survive
  longer if a key still references them. Cleanup runs every five minutes.
- Shutdown drains, then requests cancellation. A blocking SDK call already in
  progress can outlive the configured shutdown wait. Restart reconciles
  durable admissions and staged vectors. Interrupted jobs do not resume.

## Deploy and configure

Run **one app worker, one replica per workspace database and collection pair**.
Keep SQLite, including its WAL while running, on a private persistent volume
that supports SQLite locking. Do not run old and new workers against the same
database during deployment. Use HTTPS, `SESSION_SECURE=true`, and set
`PUBLIC_ORIGIN` to the exact public HTTPS origin. Leave Uvicorn proxy header
rewriting disabled with `--no-proxy-headers`. Only configure JSON
`TRUSTED_PROXY_NETWORKS` CIDRs for proxies that append the actual incoming
address to `X-Forwarded-For`. Strip client-provided forwarding headers at the
public edge, restrict upstream access, and maintain an ingress body and request
timeout. Origin-less non-browser clients can still authenticate. Explicit CORS
origins control cross-origin reads and preflights. Browser mutations must match
the configured public origin and SameSite cookies still apply.

See [the example environment](.env.example) for all settings. Fields ending in
`_SECONDS` use seconds, `MAX_API_BODY_BYTES` uses bytes,
`MAX_TRANSCRIPT_CHARS` uses characters, and the other numeric capacity
settings use counts. `RATE_LIMIT_ENABLED=false` disables only request limits.
Choose production values after observing traffic and SQLite contention. Set
`ALLOW_SIGNUP=false` if registration should be private.

## Migrate, recover and roll back

1. Stop the worker. Back up SQLite using its backup API or the `sqlite3 .backup`
   command, and take a matching Qdrant snapshot or backup of the collection.
   Keep this pair together. Copying only the live SQLite main file can miss WAL
   changes.
2. Start the new worker. SQLite applies versioned migrations at startup in an
   immediate transaction. Existing accounts, sessions, playlists, and videos
   remain in place. Check readiness and verify an existing tenant's saved
   captioned video before admitting traffic.
3. To roll back, stop the worker and restore the matching pre-upgrade SQLite and
   Qdrant backups before running the previous version. This discards changes
   made after the backup. An old binary cannot honor generation pointers, and
   restoring only SQLite may leave pointers to retired or missing vectors.
   Prefer a forward fix if recent writes must be retained.
4. After an outage, inspect readiness and poll the original job. An interrupted
   import can be submitted again with a fresh key. Abandoned staged and retired
   generations are retried by cleanup. Leave collection deletion and rebuilds
   out of routine recovery. Keep the embedding model, dimension, and collection
   paired with their SQLite database. Model changes can require a separate
   collection and deliberate reindexing even when the vector dimension agrees.

Tenant-owned legacy vectors with no generation are queried only through a
ready video row in the same tenant and playlist. Successful reindexing retires
those vectors through the generation ledger. Vectors with no tenant ownership
remain excluded and untouched.

See the [Phase 1 engineering guide](docs/phase-1-reliability-security.md) for
execution diagrams, design trade-offs, and failure scenarios.

## Test

```sh
uv run pytest -v
uv run ruff check .
node --check static/app.js
```

Tests use temporary SQLite, in-memory Qdrant, and mocked YouTube, Gemini, and
Groq. For a live check with your credentials, try a public video with captions
and one without. In the first, ask a question and click a timestamp. In the second,
verify the player still loads and the app explains why chat is unavailable. Try
a second account in a private window: it should start with an empty library.

For strict-mode schema migration, caption retry, and the trailer smoke test, see
[the Phase 1 bug-fix report](docs/phase-1-bug-fix-report.md).
