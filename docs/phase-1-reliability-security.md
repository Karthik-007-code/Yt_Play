# PlayTube 2.0 Phase 1

PlayTube is a modular FastAPI application. SQLite owns accounts, session
digests, the workspace catalog, admission decisions, and generation pointers.
Qdrant holds tenant-tagged caption vectors. Gemini embeds captions and
questions, and Groq answers from retrieved text. YouTube playback runs in the
browser and remains available independently of caption preparation.

## 1. Sliding-window rate limiting

Rate limiting caps request frequency. Before Phase 1, public authentication
could invoke scrypt on every request, and one tenant could repeatedly trigger
provider work or interfere with other users.

| Algorithm | How it works | Trade-off |
|---|---|---|
| Fixed window | Count requests in aligned time buckets. | Cheap and compact, with a burst possible on each side of a boundary. |
| Sliding window | Count accepted requests during the immediately preceding interval. | Exact rolling limits and actual retry timing, with one stored event per accepted request. |
| Token bucket | Refill credits continuously and spend one per request. | Efficient and useful when a configurable burst is acceptable. |
| Leaky bucket | Drain admitted work at a steady rate and bound the waiting backlog. | Smooths outgoing traffic at the cost of delay or rejection when the buffer fills. |

`RateLimiter.consume` in [rate_limiter.py](../app/services/rate_limiter.py)
uses `BEGIN IMMEDIATE` before counting and inserting. SQLite serializes
competing writers. If two requests see the last allowance in succession, only
the first commits an event. Authentication policies run before scrypt; private
policies use `_signed_in` in [main.py](../app/main.py). Each dedicated policy
replaces the general tenant policy. Cleanup removes expired rows. SQLite
errors become controlled 503 responses so an outage cannot switch off admission.

```mermaid
flowchart TD
    A[Resolve source IP or signed-in tenant] --> B[Begin SQLite write transaction]
    B --> C[Count unexpired events for this policy and identity]
    C --> D{Allowance available?}
    D -- Yes --> E[Insert event and commit]
    E --> F[Proceed with request]
    D -- No --> G[Calculate first expiry and return 429]
```

The window is anchored by individual accepted events, so a 60-second policy
doesn't refill at a wall-clock minute boundary. Reset is the next expiry as
an epoch second rounded up. SQLite is suitable for a single worker with
moderate traffic. Write contention and event volume would drive a move to a
Redis sorted-set script that prunes, counts and inserts atomically. Account-wide
login lockouts were omitted because they also let an attacker lock out a
victim. The IP policy and global scrypt concurrency protect CPU and memory.
Credential stuffing from many IPs remains a risk worth monitoring.

## 2. Quotas and reservations

A quota limits cumulative work or storage. Previously ingestion had a
per-playlist video cap and concurrency semaphore, with no tenant resource
ledger. Several independent jobs could together consume unbounded daily API
calls or grow the catalog.

`QuotaManager` in [quota_manager.py](../app/services/quota_manager.py) uses
`quota_usage` rows keyed by tenant, resource, and UTC period start. Its
nonnegative counters distinguish settled usage from capacity held by unfinished
admissions. `consume_chat` charges a validated question before provider work,
including no-answer and provider-failure outcomes. `admit` charges the accepted
job once and reserves up to the smaller of the job video cap and remaining
daily video capacity. The catalog and reservation reconciliation occur in the
same write transaction. Admission and reconciliation serialize concurrent
checks with their corresponding writes.

```mermaid
flowchart TD
    A[Validate ingest request] --> B[Atomically charge job and hold provisional video capacity]
    B --> C[Load bounded YouTube metadata]
    C --> D{Metadata and capacity checks pass?}
    D -- Yes --> E[Save catalog and settle distinct video count in one transaction]
    E --> F[Attempt caption indexing]
    D -- No --> G[Release unused hold and keep job charge]
    F --> H[Finalize job]
    G --> H
```

If two jobs compete for video capacity, a provisional hold can temporarily
delay a request that would have fit after metadata reconciliation. This
prevents both jobs from committing the same allowance. When the actual playlist
is larger than the initial hold, reconciliation can use unreserved capacity
still available on the admission day; otherwise the job fails before caption
work and the unused hold is released. The endpoint does not silently trim the
playlist to fit a quota. YouTube extraction still observes the requested job
cap. One stored video means one catalog placement, so the same YouTube video in
two playlists uses two placements. Watch-only, already indexed, and forced
submissions count once per distinct video in an accepted catalog save.
Authentication, validation, rate rejection and idempotent replay do not charge
operation quota. Cancelling or encountering provider failures after a catalog
save retains the charge. A crash before the save releases the unused hold at
startup; a crash after the save preserves settled usage.

Start with the limits in [the example environment](../.env.example). Daily
counters reset at midnight UTC, including for users whose local day has a
different boundary. `GET /api/usage` returns the current session's counters
and reset timestamps. PostgreSQL can migrate this ledger using row locks or
conditional updates and the same transaction boundaries. Quota semantics stay
independent of any distributed rate limiter.

## 3. Readiness and liveness

Liveness answers whether the API can respond. Readiness answers whether it can
serve expected traffic. The old `/api/health` compatibility endpoint only
reports credential configuration. Its original `status` and `keys_configured`
fields remain public. Internal model and collection metadata were removed.
The old response couldn't identify a broken database, missing
collection, or vector schema mismatch.

`Readiness.get` in [health.py](../app/services/health.py) runs SQLite and
Qdrant probes concurrently. SQLite checks access to the workspace schema and
acquires an immediate transaction. Qdrant reads the collection's unnamed
vector size and cosine distance, keyword index schema, and synthetic filtered
counts without creating or changing anything. The probe
uses one in-flight check per dependency with a bounded HTTP wait and a short
result cache. Gemini and Groq are marked configured or missing without paid
inference. Timeouts and dependency failures return sanitized 503 payloads.
Liveness never accesses those dependencies.

The cache trades recent accuracy for reduced load. A timed-out blocking check
can keep running and subsequent checks reuse that pending work rather than
starting parallel probes. Configured credentials can still be invalid or
throttled. Browser playback remains available if AI providers fail and the user
can still access the catalog. Future monitoring can add out-of-band provider
canaries with a dedicated budget and alerting based on observed request errors.

## 4. Background jobs and backpressure

Backpressure is the decision to reject new work when the finite queue is full.
Previously a semaphore limited parallel video operations while accepted jobs
could launch unlimited waiting tasks and remain in memory after completion.

`IngestionManager.submit` and `_execute` in
[ingest.py](../app/services/ingest.py) use a bounded admission queue, tenant
active-job limits, a fixed number of running job slots, and the existing
video-operation semaphore. A per-tenant playlist lock excludes concurrent
refresh and deletion. Progress stays in memory and terminal progress records
expire or are evicted at the configured cap. SQLite keeps compact outcome
records for retention and idempotent replays. The guard in the lifespan stops
new submissions during shutdown. Cleanup periodically deletes expired
admissions, sessions, retry keys and request events, and reconciles deferred
index cleanup.

```mermaid
stateDiagram-v2
    [*] --> queued: admission commits
    queued --> running: job slot acquired
    running --> done: work finishes
    running --> failed: timeout or preparation failure
    queued --> cancelled: shutdown
    running --> cancelled: shutdown
    queued --> failed: interrupted process detected
    done --> [*]: retention or eviction
    failed --> [*]: retention or eviction
    cancelled --> [*]: retention or eviction
```

A tenant can receive 429 even when the global queue has room. Full global
admission returns 503. A finished task releases its reservation and playlist
lock. SQLite finalization failures temporarily pause new ingestion admissions
until periodic maintenance succeeds. Running jobs are never pruned as old
terminal records. Execution timeout begins after a job gets a running slot.
Blocking operations are awaited before their locks can be released, so their
return time can extend execution and cancellation. Shutdown itself bounds
its waits and leaves unfinished rows recoverable. The hosting supervisor needs
a termination window compatible with provider timeouts. Restart marks
unfinished jobs interrupted and does not resume them. Use one worker and one
replica. A durable queue with lease renewal and fencing is the next step if
work must resume or run on several workers.

## 5. Request idempotency

Idempotency lets a client retry an uncertain submission without repeating
its effects. The old deterministic point IDs prevented some duplicate vector
inserts, but still let duplicate HTTP requests consume job and provider
capacity after the original had finished.

The ingestion endpoint accepts an optional opaque `Idempotency-Key` up to
128 printable ASCII characters. `QuotaManager.admit` hashes the canonical
YouTube URL, force flag, and requested cap. The key is scoped to tenant and
operation. Admission, quota, and key creation share one SQLite transaction.
The frontend generates a random 128-bit key for a submission and keeps it
across retryable errors in the current workspace session. After confirmation
or a deliberate change of payload, the next operation gets a fresh key.

```mermaid
flowchart TD
    A[Authenticated request and optional retry key] --> B{Unexpired or active key exists?}
    B -- No --> C[Atomically register job, quota and key]
    C --> D[Schedule accepted job]
    B -- Yes --> E{Canonical hash matches?}
    E -- Yes --> F[Return original job ID]
    E -- No --> G[Return 409]
```

A crash after commit and before scheduling leaves an interrupted operation
that still resolves with the original ID. The user can submit again with a
new key. When the retry key expires and the original is terminal, cleanup
removes the binding. Quota still protects new requests. Reloading the browser
clears the in-page retry key. Persistent client retry state or an authenticated
recent-imports screen would bridge reloads. A database-backed outbox would
bridge admission and work delivery without making operations run twice when
a worker retries.

## 6. Versioned indexing and cross-database consistency

Versioned indexing creates a complete candidate index beside the currently
searchable one. Before this change, force refresh deleted the old chunks
before upserting replacements. A partial upload or crash could destroy a
working index and leave the catalog out of sync.

`_publish_generation` in [ingest.py](../app/services/ingest.py) validates
counts and finite vectors at the configured dimension. It writes a staging
ledger row, then upserts points tagged with tenant, playlist, video, chunk,
generation, embedding model and dimension. Deterministic IDs now include
generation. The existing Qdrant upload waits for each batch and an exact
scoped count verifies completeness. `IndexVersions.activate` in
[index_versions.py](../app/services/index_versions.py) atomically updates the
SQLite active pointer and ready metadata, and schedules the old generation
for cleanup in that same transaction.

```mermaid
flowchart TD
    A[Claim tenant and playlist operation] --> B[Fetch and clean captions, chunk, embed and validate]
    B --> C[Record staging generation in SQLite]
    C --> D[Upload generation-scoped vectors to Qdrant]
    D --> E{Exact scoped chunk count matches?}
    E -- Yes --> F[Commit active pointer and metadata in SQLite]
    F --> G[Retire previous generation after grace period]
    E -- No --> H[Keep previous pointer and mark stage obsolete]
    D -- Upload failure --> H
    F -- Transaction failure --> H
```

Retrieval takes a snapshot at vector-search time and pairs each video ID
with its own generation in [vector_store.py](../app/services/vector_store.py).
Pinning protects in-flight searches until Qdrant returns; later answer
generation uses returned text and doesn't need that generation to remain in
the collection. Cleanup also waits for the configured grace period.
Tenant-owned legacy points with no version stay visible only for ready catalog
videos whose pointer is unset. Unowned points never satisfy the tenant filter.

SQLite and Qdrant cannot commit one transaction together. A failure before
activation leaves the previous pointer intact and retires staging points.
Startup converts interrupted stages to obsolete. A failure after activation
leaves the active replacement intact and obsolete vectors durably queued.
Cleanup rechecks the current pointer and uses all four identifiers to delete
only the target generation. Playlist deletion first removes catalog visibility
and schedules exact cleanup transactionally under the same operation lock.
Cleanup failures are retried. Different generations use extra storage during
the grace period or a Qdrant outage. Unknown legacy orphan points from before
the migration are deliberately left alone. A remotely timed-out write may have
an uncertain outcome; grace allows typical late writes to settle, while an
arbitrarily delayed server-side write needs an operational reconciliation scan.
Continuous audits could detect that drift in a later phase, and distributed
workers would need read leases and fenced generation ownership.

## 7. Security, migration and frontend integration

The app keeps scrypt with random salts, hashed opaque tokens at rest,
HttpOnly cookies, SameSite Strict, expiry, logout revocation, and tenant scope
resolved from the server session. The public origin can be pinned through
`PUBLIC_ORIGIN`. `client_identity` starts at the socket peer and uses the
rightmost untrusted forwarding hop only behind an explicit trusted CIDR.
Uvicorn header rewriting must be disabled so the app sees that socket peer.
The ingress should strip untrusted headers, enforce its own time and upload
limits, and serve HTTPS with secure cookies enabled.

The old handlers relied mostly on schema lengths and a provider error path
could log raw SDK exceptions. The updated HTTP middleware bounds incoming JSON
bytes, validation errors avoid echoing user input, password hashing has a small
global concurrency cap, chat has a separate bounded admission gate, and provider errors are sanitized at the request and
job boundaries. Streaming pulls deltas as the client consumes them and caps
accumulated output. Provider socket timeouts and caption/chunk caps limit
resource use. Blocking Python threads are still cooperative. Transcript titles,
caption text and history are untrusted. The model receives explicit grounding
and impersonation guidance and has no tools or cross-tenant access; misleading
answers remain possible. The browser continues using text nodes and vetted
YouTube links.

[migrations.py](../app/migrations.py) applies schema versions through
`PRAGMA user_version` in one immediate SQLite transaction. Existing account,
session and catalog rows are preserved, with a nullable generation pointer
added to videos. Application code supplies scoped identifiers to durable
tables. A migration failure rolls back; a database created by a newer
migration fails fast. The [deployment guide](../README.md) describes paired
backups, smoke checks and rollback. A future PostgreSQL migration should
preserve tenant-scoped keys, session digests, and active generation ownership
as explicit import invariants.

[app.js](../static/app.js) keeps the workspace layout and safe rendering.
It shows remaining daily capacity, countdowns based on Retry-After, job
outcomes, and separate hints for application and dependency failure. Polling
backs off after throttling or temporary errors. Captions and usage may change
between UI refreshes; the server always decides whether to admit work.

## Verification

Run `uv run pytest -v`, `uv run ruff check .`, and
`node --check static/app.js`. The automated tests use temporary SQLite
databases, isolated in-memory Qdrant, and provider substitutes. The test
fixtures do not contact the configured production collection. A staging
deployment should still validate the real reverse-proxy chain, Qdrant Cloud
replica settings, and provider credentials before enabling traffic.
