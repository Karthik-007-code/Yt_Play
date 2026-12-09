# Phase 1 bug fix report

## Incident and reproduction

The reported [Avengers: Doomsday trailer](https://www.youtube.com/watch?v=Wb8Tq_HD4E8)
played in the browser and displayed a CC control. The import reached embeddings,
then Qdrant rejected the generation count with HTTP 400. PlayTube did not
publish the transcript, Ask stayed disabled, and the question counter stayed
at zero. The browser's CC control and PlayTube's server-side transcript
pipeline are separate.

A read-only query of the existing local SQLite file found two catalog rows for
the trailer. Both had transcript status `error`, zero chunks and no active
version. The generation ledger contained six obsolete entries across the
database. No application server or remote provider was started for this
inspection. No local server log file was available in the repository, so the
original provider response is attributed to the live report.

To reproduce the protocol failure, run
`uv run pytest -q tests/test_strict_collection.py`. The strict-server substitute
models a cosine collection with the original three keyword indexes. Its exact
count rejects the nested generation filter with the reported HTTP 400 when
`index_version` is missing. Before the fix, the regression test failed at that
count after the initializer returned success. The in-memory Qdrant client
does not enforce keyword indexes, which is why the previous tests passed.

## Root cause and fix

- [Collection reconciliation](../app/services/vector_store.py#L232) previously
  created indexes for tenant, playlist, and video only. The SQLite migration
  added the generation ledger and active pointer. Qdrant's payload schema is
  separate and the list of indexes to create was not updated.
- [Generation verification](../app/services/vector_store.py#L367) uses an exact
  count scoped by tenant, playlist, video, and generation. Previously, a filter
  rejection and an incomplete upload both collapsed into a generic verification
  failure. The rejection blocked [SQLite activation](../app/services/index_versions.py#L33),
  which explains the zero active chunks.
- [Readiness](../app/services/health.py#L50) checked the vector configuration
  without checking payload indexes or exercising a filter. It now reports
  connectivity, collection, vector configuration, payload indexes, and filter
  operations separately. Existing `checks` keys remain available. Gemini and
  Groq are reported as configured when their keys are present.
- [Ingestion](../app/services/ingest.py#L166) now waits for collection
  reconciliation before embeddings. The collection initializer serializes
  concurrent application calls, creates a missing collection if needed,
  validates cosine vectors and keyword types, creates only missing indexes
  with `wait=True`, rereads the schema, and probes versioned and legacy
  filters using synthetic IDs. It creates no probe points and leaves strict
  mode in place. A failed check does not set the ingestion cache. Schema
  changes and runtime filter errors invalidate cached observations.
- [Publishing](../app/services/ingest.py#L738) still validates embeddings and
  counts unique chunk identifiers before uploading. New generation vectors
  must pass their own exact count before the SQLite pointer and ready metadata
  commit together. Failed replacement attempts preserve the old pointer and
  chunk count. Logs correlate each stage with a job ID and report safe
  diagnostics such as HTTP status, named fields, and expected/actual counts.
- [Chat gating and retry](../static/app.js#L392) require ready metadata and
  a positive active chunk count. Retryable failures offer an action that uses
  the existing import endpoint. Its new submission gets a fresh key, and
  ambiguous network retries reuse that key. A completed job reloads the
  catalog, usage, and readiness without a page reload.

```mermaid
sequenceDiagram
    participant I as Ingestion
    participant Q as Qdrant
    participant S as SQLite
    participant U as Workspace
    rect rgb(58, 36, 36)
      Note over I,U: Before
      I->>Q: Ensure vectors and original three indexes
      I->>Q: Upload versioned points
      I->>Q: Exact count with index_version filter
      Q-->>I: HTTP 400 from strict mode
      I->>S: Leave pointer unset and retire staging generation
      S-->>U: Zero active chunks
    end
    rect rgb(31, 57, 47)
      Note over I,U: After
      I->>Q: Validate vectors and reconcile four keyword indexes
      I->>Q: Reread schema and probe synthetic filters
      Q-->>I: Operational schema verified
      I->>I: Embed chunks and validate dimensions
      I->>S: Register staging generation
      I->>Q: Upload and count tenant, playlist, video and generation
      Q-->>I: Exact expected count
      I->>S: Atomically activate generation and store its chunk count
      S-->>U: Ready transcript and active chunks
    end
```

## Recover an affected workspace

1. Take a matched SQLite backup and Qdrant snapshot before a deployment
   change. Start the updated worker against the intended collection only
   when authorized to reconcile its schema. Startup or the next caption
   import can add the missing keyword index. Readiness itself is read-only.
2. Check `GET /api/health/live` and `GET /api/health/ready`. A healthy remote
   collection reports all five Qdrant checks as verified. Check the Qdrant
   collection schema for keyword indexes on `tenant_id`, `playlist_id`,
   `video_id`, and `index_version`.
3. If readiness reports an incompatible index type, keep existing data and
   stop schema writes. Back up the matched pair, inspect payload values on
   an isolated restored collection, and correct the index type there after
   verifying the payload strings. Validate readiness, legacy queries, and
   generation counts on the isolated copy before switching to it. Replacing
   a live incompatible index requires a separately authorized maintenance
   window because strict-filter operations can fail while it is being rebuilt.
4. Select the saved video or playlist and choose **Retry caption preparation**,
   or resubmit the same URL as a deliberate new operation. Ordinary retry
   skips already indexed videos. Retrying a failed forced refresh in the
   same page repeats the original force option. An old accepted retry key
   intentionally returns the old job.
5. Existing failed generations lack a durable manifest of expected point IDs,
   embedding model, and dimensions. A filtered count alone cannot certify
   them. The existing generation ledger retires these attempts. A fresh
   retry creates a new generation and activates it only after verification.
   Cleanup retains its tenant, playlist, video and generation scope. It
   never requires a collection reset or a tenant quota reset.

An accepted import still counts toward the daily jobs allowance. A video
counts after its catalog save, even if caption work later fails. Unused
reservations are released under the existing policy. A disabled Ask button,
client-side rejection, unauthorized request, or rate rejection uses no
chat quota. A valid, admitted chat request counts once, including no-caption,
empty retrieval, provider failure, and successful outcomes. A schema-invalid
request may still use rate-limit capacity.

## Authorized live smoke test

The strict-mode tests simulate the server's rejection, and the integration
test combines that contract with local Qdrant retrieval and fixture providers.
The fixture answer to “What is Doom?” and its timestamp are test data. They
are not a claim about the real trailer. No live playback, YouTube transcript
request, paid embedding or Groq call, cloud schema change, or cloud deletion
was performed during this fix.

In an authorized local or staging run, submit
`https://www.youtube.com/watch?v=Wb8Tq_HD4E8` in the workspace. Verify playback
and look for `GENERATION_VERIFIED` with matching counts, then
`GENERATION_ACTIVATED` and `VIDEO_READY` on the same job. Confirm active
metadata via the authenticated videos endpoint. A read-only SQLite check
for the trailer can also show counts without exposing tenant IDs or transcripts.

```sql
SELECT active_version IS NOT NULL AS has_active_version,
       json_extract(data, '$.transcript_status') AS status,
       json_extract(data, '$.chunk_count') AS chunks
FROM videos
WHERE video_id = 'Wb8Tq_HD4E8';
```

Ask “What is Doom?” and confirm the chat API request and counter increment.
If the retrieved captions support an answer, verify its timestamp against the
player. If context is insufficient, expect an abstention. If the trailer
captions cannot be fetched server-side, repeat with a video already known
to have retrievable captions in that environment.

## Rollback and lessons

The fix adds a compatible Qdrant keyword index and changes no SQLite schema
version. For a code rollback to the previous Phase 1 build, stop the worker,
roll back the code, and leave the added keyword index in place. Use a matched
SQLite and Qdrant backup only if data restoration is needed. Preserve current
backups before restoring because restoration discards changes after the
snapshot. Older pre-generation builds require the original paired rollback
procedure in the README.

A database can be reachable while enforcing a schema that rejects a valid
application operation. Readiness needs to exercise that contract. In-memory
database tests still help check retrieval and consistency, while strict-mode
coverage needs a server or a separate contract test. PlayTube still requires
a single worker per database/collection pair. Provider calls can finish after
an HTTP timeout, and successful readiness does not certify provider inference
or future schema stability.

## Verification

- `uv run pytest -v` passed all 80 tests, including 12 new strict-schema and
  accounting cases.
- `uv run ruff check .`, `node --check static/app.js`, and `git diff --check` passed.
- `node --test tests/test_frontend.cjs` passed two cases covering chat gating
  and retry IDs in a mocked DOM. Interactive browser rendering and live services remain unverified.
