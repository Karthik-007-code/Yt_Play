from __future__ import annotations

import asyncio
import logging
import math
import sqlite3
import uuid
from dataclasses import dataclass, field
from time import monotonic, time

from app.config import Settings
from app.schemas import (
    IngestResponse,
    JobStatusResponse,
    PlaylistVideo,
    SkippedVideo,
    VideoProgress,
)
from app.services.chunker import chunk_transcript
from app.services.embeddings import EmbeddingError, EmbeddingService
from app.services.index_versions import IndexVersions
from app.services.quota_manager import QuotaManager
from app.services.service_error import ServiceError
from app.services.vector_store import QdrantVectorStore, VectorStoreError
from app.services.youtube import (
    ParsedYouTubeURL,
    PlaylistMetadata,
    TranscriptSkippedError,
    VideoMetadata,
    YouTubeFetchError,
    fetch_transcript,
    list_playlist_videos,
    parse_youtube_url,
)
from app.workspaces import WorkspaceStore

logger = logging.getLogger(__name__)


class PlaylistBusy(RuntimeError):
    """A change to the same playlist is already in progress."""


@dataclass
class _JobRecord:
    job_id: str
    tenant_id: str
    playlist_id: str
    playlist_title: str | None = None
    status: str = "queued"
    total_videos: int = 0
    processed: int = 0
    indexed: int = 0
    skipped: list[SkippedVideo] = field(default_factory=list)
    videos: list[VideoProgress] = field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    created_at: float = field(default_factory=time)
    started_at: float | None = None
    updated_at: float = field(default_factory=time)
    completed_at: float | None = None
    expires_at: float | None = None

    def to_schema(self) -> JobStatusResponse:
        return JobStatusResponse(
            job_id=self.job_id,
            playlist_id=self.playlist_id,
            playlist_title=self.playlist_title,
            status=self.status,  # type: ignore[arg-type]
            total_videos=self.total_videos,
            processed=self.processed,
            indexed=self.indexed,
            skipped=list(self.skipped),
            videos=list(self.videos),
            error=self.error,
            error_code=self.error_code,
            created_at=self.created_at,
            started_at=self.started_at,
            updated_at=self.updated_at,
            completed_at=self.completed_at,
            expires_at=self.expires_at,
        )


class IngestionManager:
    """Coordinates background ingestion jobs and tracks per-video progress."""

    def __init__(
        self,
        embeddings: EmbeddingService,
        vector_store: QdrantVectorStore,
        catalog: WorkspaceStore,
        default_max_videos: int = 50,
        concurrency: int = 3,
        settings: Settings | None = None,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.catalog = catalog
        self.default_max_videos = default_max_videos
        self.concurrency = concurrency
        self.settings = settings or Settings(_env_file=None)
        self.quota = QuotaManager(catalog, settings) if settings is not None else None
        self.indexes = (
            IndexVersions(
                catalog, vector_store, self.settings.index_cleanup_grace_seconds
            )
            if vector_store is None or isinstance(vector_store, QdrantVectorStore)
            else None
        )
        self._accepting = True
        self._admission_lock = asyncio.Lock()
        self._submissions: set[asyncio.Task] = set()
        self._unfinalized: dict[str, tuple[str, str | None, str | None]] = {}
        self._job_slots = asyncio.Semaphore(concurrency)
        self._jobs: dict[str, _JobRecord] = {}
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()
        self._active: set[tuple[str, str]] = set()
        self._workers = asyncio.Semaphore(concurrency)
        self._collection_lock = asyncio.Lock()
        self._collection_ready = False
        self._collection_revision = None

    def _claim(self, tenant_id: str, playlist_id: str) -> tuple[str, str]:
        key = (tenant_id, playlist_id)
        if key in self._active:
            raise PlaylistBusy(
                "This playlist is being updated. Try again when it's finished."
            )
        self._active.add(key)
        return key

    async def delete_playlist(self, tenant_id: str, playlist_id: str) -> bool:
        async with self._admission_lock:
            key = self._claim(tenant_id, playlist_id)
        try:
            if self.indexes is not None:
                return await self._blocking(
                    self.indexes.delete_playlist, tenant_id, playlist_id
                )
            videos = await self._blocking(
                self.catalog.list_videos, tenant_id, playlist_id
            )
            if not videos:
                return False
            # A watch-only playlist can be removed without Qdrant.
            if any(
                v.chunk_count or v.transcript_status in {"pending", "error"}
                for v in videos
            ):
                await self._ensure_collection()
                await self._blocking(
                    self.vector_store.delete_playlist, playlist_id, tenant_id=tenant_id
                )
            return await self._blocking(
                self.catalog.delete_playlist, tenant_id, playlist_id
            )
        finally:
            self._active.discard(key)

    async def cleanup_indexes(self):
        if self.indexes and self.settings.qdrant_url and self.settings.qdrant_api_key:
            await self._blocking(self.indexes.cleanup)

    async def _ensure_collection(self) -> None:
        if self.quota is not None and not all(
            self.settings.keys_configured()[key]
            for key in ("gemini_api_key", "qdrant_url", "qdrant_api_key")
        ):
            raise VectorStoreError("Caption services are not configured.")
        async with self._collection_lock:
            revision = getattr(self.vector_store, "schema_revision", None)
            if not self._collection_ready or revision != self._collection_revision:
                self._collection_ready = False
                await self._blocking(self.vector_store.ensure_collection)
                self._collection_revision = getattr(
                    self.vector_store, "schema_revision", None
                )
                self._collection_ready = True

    def start_ingest(
        self,
        url: str,
        force: bool = False,
        max_videos: int | None = None,
        *,
        tenant_id: str,
    ) -> IngestResponse:
        """Validate YouTube URL, create background job, and return job_id immediately."""
        if self.quota is not None:
            raise RuntimeError("Use async submit for quota-controlled ingestion.")
        parsed = parse_youtube_url(url)
        limit = min(max_videos or self.default_max_videos, self.default_max_videos)
        return self._schedule(parsed, force, limit, tenant_id, str(uuid.uuid4()))

    async def submit(self, url, force, max_videos, *, tenant_id, idempotency_key):
        if not self._accepting or self._unfinalized:
            raise ServiceError(
                503, "SHUTTING_DOWN", "Imports are temporarily unavailable."
            )
        if idempotency_key is not None and (
            not 1 <= len(idempotency_key) <= 128
            or any(not 33 <= ord(char) <= 126 for char in idempotency_key)
        ):
            raise ServiceError(
                400, "INVALID_IDEMPOTENCY_KEY", "Invalid import retry key."
            )
        parsed = parse_youtube_url(url)
        limit = min(max_videos or self.default_max_videos, self.default_max_videos)
        if parsed.kind == "video":
            limit = 1
        if self.quota is None:
            return self.start_ingest(url, force, max_videos, tenant_id=tenant_id)
        if (
            len(self._submissions)
            >= self.settings.max_global_queued_jobs + self.concurrency
        ):
            raise ServiceError(
                503,
                "QUEUE_FULL",
                "Imports are busy. Try again shortly.",
                headers={"Retry-After": "5"},
            )
        task = asyncio.create_task(
            self._submit(parsed, force, max_videos, limit, tenant_id, idempotency_key)
        )
        self._submissions.add(task)

        def finished(completed):
            self._submissions.discard(completed)
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def _submit(self, parsed, force, requested, limit, tenant_id, key):
        async with self._admission_lock:
            if not self._accepting or self._unfinalized:
                raise ServiceError(
                    503, "SHUTTING_DOWN", "Imports are temporarily unavailable."
                )
            job_id = str(uuid.uuid4())
            replay = await self._blocking(
                self.quota.admit,
                tenant_id,
                parsed.playlist_id,
                job_id,
                parsed.canonical_url,
                force,
                requested,
                limit,
                key,
                (tenant_id, parsed.playlist_id) in self._active,
            )
            if replay:
                return IngestResponse(job_id=replay[0], playlist_id=replay[1])
            return self._schedule(parsed, force, limit, tenant_id, job_id)

    def _schedule(self, parsed, force, limit, tenant_id, job_id):
        key = self._claim(tenant_id, parsed.playlist_id)
        record = _JobRecord(
            job_id=job_id,
            tenant_id=tenant_id,
            playlist_id=parsed.playlist_id,
            status="queued",
        )
        self._jobs[job_id] = record

        task = asyncio.create_task(self._execute(record, parsed, force, limit))
        self._tasks.add(task)

        def finished(completed: asyncio.Task[None]) -> None:
            self._tasks.discard(completed)
            self._active.discard(key)
            if not completed.cancelled() and completed.exception():
                logger.error("An ingestion task could not finalize.")

        task.add_done_callback(finished)

        return IngestResponse(job_id=job_id, playlist_id=parsed.playlist_id)

    def get_job(self, job_id: str, *, tenant_id: str) -> JobStatusResponse | None:
        """Return current job progress snapshot or None if unknown."""
        record = self._jobs.get(job_id)
        return (
            record.to_schema()
            if record is not None
            and record.tenant_id == tenant_id
            and (record.expires_at is None or record.expires_at > time())
            else None
        )

    async def job_status(self, job_id, *, tenant_id):
        snapshot = self.get_job(job_id, tenant_id=tenant_id)
        if snapshot is not None:
            return snapshot
        if self.quota is None or len(job_id) > 64:
            return None
        row = await self._blocking(self.quota.job, tenant_id, job_id)
        if row is None:
            return None
        return JobStatusResponse(
            job_id=job_id,
            playlist_id=row["playlist_id"],
            status=row["state"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            updated_at=row["completed_at"] or row["started_at"] or row["created_at"],
            completed_at=row["completed_at"],
            expires_at=row["expires_at"],
            error_code=row["error_code"],
            error=row["error_message"],
        )

    async def maintenance(self):
        for job, (outcome, code, message) in list(self._unfinalized.items()):
            await self._blocking(self.quota.finish, job, outcome, code, message)
            self._unfinalized.pop(job, None)
        await self._blocking(self.quota.cleanup)

    def prune(self):
        now = time()
        terminal = sorted(
            (job for job in self._jobs.values() if job.expires_at is not None),
            key=lambda job: job.completed_at,
            reverse=True,
        )
        for index, job in enumerate(terminal):
            if index >= self.settings.max_retained_jobs or job.expires_at <= now:
                self._jobs.pop(job.job_id, None)

    async def _execute(self, record, parsed, force, limit):
        outcome = "failed"
        has_slot = False
        try:
            await self._job_slots.acquire()
            has_slot = True
            if self.quota:
                await self._blocking(self.quota.start, record.job_id)
            record.status = "running"
            record.started_at = record.updated_at = time()
            self._log_stage(record, "INGESTION_STARTED")
            async with asyncio.timeout(self.settings.job_execution_timeout_seconds):
                await self._run_job(record, parsed, force, limit)
            if record.videos and all(
                video.status == "failed" for video in record.videos
            ):
                record.error_code = (
                    record.videos[0].error_code or "CAPTIONS_PREPARATION_FAILED"
                )
                record.error = record.videos[0].reason
            else:
                outcome = "done"
        except asyncio.CancelledError:
            outcome = "cancelled"
            record.error_code = "JOB_CANCELLED"
            record.error = (
                "This import was stopped. Submit the link again to restart it."
            )
            raise
        except TimeoutError:
            record.error_code = "JOB_TIMEOUT"
            record.error = "This import took too long. Try again later."
        except ServiceError as exc:
            record.error_code = exc.body["code"]
            record.error = str(exc)
        except YouTubeFetchError:
            record.error_code = "YOUTUBE_UNAVAILABLE"
            record.error = "Could not load this playlist from YouTube. Check the link and try again."
        except Exception:  # noqa: BLE001 -- isolate background job failures
            record.error_code = "INGESTION_FAILED"
            record.error = "Could not add this playlist. Try again later."
            logger.warning("An ingestion job failed.")
        finally:
            try:
                if self.quota:
                    await self._blocking(
                        self.quota.finish,
                        record.job_id,
                        outcome,
                        record.error_code,
                        record.error,
                    )
            except sqlite3.Error:
                self._unfinalized[record.job_id] = (
                    outcome,
                    record.error_code,
                    record.error,
                )
                logger.warning("An ingestion job needs accounting reconciliation.")
            finally:
                record.status = outcome
                record.completed_at = record.updated_at = time()
                retention = (
                    self.settings.job_retention_seconds
                    if outcome == "done"
                    else self.settings.failed_job_retention_seconds
                )
                record.expires_at = record.completed_at + retention
                self._log_stage(
                    record,
                    "INGESTION_COMPLETED",
                    status=outcome,
                    error_code=record.error_code,
                )
                if has_slot:
                    self._job_slots.release()
                self.prune()

    @staticmethod
    async def _blocking(function, *args, **kwargs):
        # Keep the job and its lock alive until the blocking operation returns.
        task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:  # noqa: BLE001 -- cancellation takes precedence here
                    break
            if not task.cancelled():
                task.exception()
            raise

    async def shutdown(self):
        self._accepting = False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.settings.job_shutdown_timeout_seconds
        if self._submissions:
            await asyncio.wait(
                self._submissions, timeout=max(0, deadline - loop.time())
            )
        if not self._tasks:
            return not self._submissions
        _, pending = await asyncio.wait(
            self._tasks, timeout=max(0, (deadline - loop.time()) / 2)
        )
        for task in pending:
            if not task.cancelling():
                task.cancel()
        if pending:
            _, pending = await asyncio.wait(
                pending, timeout=max(0, deadline - loop.time())
            )
        return not pending and not self._submissions

    async def _run_job(
        self,
        record: _JobRecord,
        parsed: ParsedYouTubeURL,
        force: bool,
        max_videos: int,
    ) -> None:
        try:
            async with self._workers:
                playlist = await self._blocking(
                    list_playlist_videos, parsed, max_videos
                )
        except YouTubeFetchError:
            if parsed.kind != "video" or not parsed.video_id:
                raise
            # Browser playback is independent of server-side metadata and captions.
            vid = parsed.video_id
            playlist = PlaylistMetadata(
                parsed.playlist_id,
                f"YouTube video {vid}",
                [
                    VideoMetadata(
                        vid,
                        f"YouTube video {vid}",
                        None,
                        None,
                        f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                        parsed.canonical_url,
                    ),
                ],
            )
        previous = await self._blocking(
            self.catalog.list_videos, record.tenant_id, playlist.playlist_id
        )
        existing = {v.video_id: v for v in previous}
        # YouTube can repeat entries. Catalog and quota operate on distinct videos.
        playlist = PlaylistMetadata(
            playlist.playlist_id,
            playlist.title,
            list(
                {
                    video.video_id: video for video in playlist.videos[:max_videos]
                }.values()
            ),
        )
        catalog_videos = [self._catalog_video(video) for video in playlist.videos]
        if self.quota:
            await self._blocking(
                self.quota.save_catalog, record.job_id, playlist.title, catalog_videos
            )
        else:
            await self._blocking(
                self.catalog.save_playlist,
                record.tenant_id,
                playlist.playlist_id,
                playlist.title,
                catalog_videos,
            )
        record.playlist_title = playlist.title
        record.total_videos = len(playlist.videos)
        record.videos = [
            VideoProgress(
                video_id=v.video_id,
                title=v.title,
                status="pending",
            )
            for v in playlist.videos
        ]

        async with asyncio.TaskGroup() as group:
            for idx, video in enumerate(playlist.videos):
                group.create_task(
                    self._process_video(
                        record=record,
                        idx=idx,
                        playlist=playlist,
                        video=video,
                        force=force,
                        previous=existing.get(video.video_id),
                    )
                )

    @staticmethod
    def _log_stage(record, event, video_id=None, **metrics):
        # Only caller-selected identifiers and metrics are included. Job ID is
        # also the correlation ID for every stage of the accepted operation.
        logger.log(
            logging.WARNING if metrics.get("error_code") else logging.INFO,
            "%s job_id=%s correlation_id=%s tenant_id=%s playlist_id=%s video_id=%s %s",
            event,
            record.job_id,
            record.job_id,
            record.tenant_id,
            record.playlist_id,
            video_id,
            " ".join(
                f"{key}={value}" for key, value in metrics.items() if value is not None
            ),
        )

    async def _process_video(
        self,
        record: _JobRecord,
        idx: int,
        playlist: PlaylistMetadata,
        video: VideoMetadata,
        force: bool,
        previous: PlaylistVideo | None,
    ) -> None:
        async with self._workers:
            record.videos[idx] = VideoProgress(
                video_id=video.video_id,
                title=video.title,
                status="processing",
            )

            stage = "transcript"
            started = monotonic()
            try:
                if video.unavailable_reason:
                    await self._mark_skipped(
                        record, idx, video, video.unavailable_reason, previous
                    )
                    return

                if not force and previous and previous.transcript_status == "ready":
                    await self._mark_ready(
                        record, idx, video, previous.chunk_count, previous.language
                    )
                    return

                transcript = await self._blocking(fetch_transcript, video.video_id)
                self._log_stage(
                    record,
                    "TRANSCRIPT_FETCHED",
                    video.video_id,
                    duration_ms=round((monotonic() - started) * 1000),
                )
                stage = "chunking"
                if (
                    sum(len(segment.text) for segment in transcript.segments)
                    > self.settings.max_transcript_chars
                ):
                    raise TranscriptSkippedError(
                        "Captions exceed the supported length."
                    )
                chunks = chunk_transcript(transcript.segments)
                if len(chunks) > self.settings.max_video_chunks:
                    raise TranscriptSkippedError(
                        "Captions exceed the supported length."
                    )
                if not chunks:
                    await self._mark_skipped(
                        record,
                        idx,
                        video,
                        "Transcript contained no usable text",
                        previous,
                    )
                    return

                self._log_stage(
                    record, "CHUNKS_CREATED", video.video_id, count=len(chunks)
                )
                stage = "qdrant_schema"
                await self._ensure_collection()
                self._log_stage(record, "QDRANT_SCHEMA_VERIFIED", video.video_id)
                stage = "embedding"
                texts = [chunk.text for chunk in chunks]
                vectors = await self._blocking(self.embeddings.embed_documents, texts)
                self._log_stage(
                    record, "EMBEDDINGS_GENERATED", video.video_id, count=len(vectors)
                )
                stage = "generation"

                payloads = [
                    {
                        "playlist_id": playlist.playlist_id,
                        "playlist_title": playlist.title,
                        "video_id": video.video_id,
                        "video_title": video.title,
                        "channel": video.channel,
                        "duration": video.duration,
                        "chunk_index": chunk.chunk_index,
                        "start_seconds": chunk.start_seconds,
                        "end_seconds": chunk.end_seconds,
                        "text": chunk.text,
                        "language": transcript.language_code,
                        "video_url": video.video_url,
                        "thumbnail": video.thumbnail,
                    }
                    for chunk in chunks
                ]

                if self.indexes:
                    await self._publish_generation(
                        record, video, transcript.language_code, payloads, vectors
                    )
                else:
                    await self._blocking(
                        self.vector_store.upsert_chunks,
                        payloads,
                        vectors,
                        tenant_id=record.tenant_id,
                    )
                await self._mark_ready(
                    record,
                    idx,
                    video,
                    len(chunks),
                    transcript.language_code,
                    persist=self.indexes is None,
                )

                self._log_stage(
                    record,
                    "VIDEO_READY",
                    video.video_id,
                    count=len(chunks),
                    duration_ms=round((monotonic() - started) * 1000),
                )

            except TranscriptSkippedError as exc:
                await self._mark_skipped(
                    record,
                    idx,
                    video,
                    "YouTube captions couldn’t be fetched. You can still watch the video and retry."
                    if exc.retryable
                    else "No readable captions available",
                    previous,
                    error_code="TRANSCRIPT_FETCH_FAILED"
                    if exc.retryable
                    else "TRANSCRIPT_UNAVAILABLE",
                    stage=stage,
                    error=exc.retryable,
                    retryable=exc.retryable,
                )
            except Exception as exc:  # noqa: BLE001 -- isolate per-video failures
                code = getattr(exc, "code", None) or (
                    "EMBEDDING_FAILED"
                    if isinstance(exc, EmbeddingError) and stage == "embedding"
                    else "TRANSCRIPT_FETCH_FAILED"
                    if stage == "transcript"
                    else "INTERNAL_ERROR"
                )
                stage = getattr(exc, "stage", stage)
                retryable = code not in {
                    "QDRANT_VECTOR_CONFIGURATION_MISMATCH",
                    "QDRANT_PAYLOAD_INDEX_TYPE_MISMATCH",
                    "QDRANT_AUTH_FAILED",
                    "EMBEDDING_DIMENSION_MISMATCH",
                }
                self._log_stage(
                    record,
                    "CAPTION_PREPARATION_FAILED",
                    video.video_id,
                    stage=stage,
                    error_code=code,
                    exception_type=type(exc).__name__,
                    provider_status=getattr(exc, "provider_status", None),
                    duration_ms=round((monotonic() - started) * 1000),
                )
                previous_ready = (
                    previous
                    and previous.transcript_status == "ready"
                    and previous.chunk_count
                )
                await self._mark_skipped(
                    record,
                    idx,
                    video,
                    "We couldn't refresh the captions. Your previous captions are still available."
                    if previous_ready
                    else (
                        "The caption search service couldn’t prepare this video. You can still watch it."
                        if isinstance(exc, VectorStoreError)
                        else "Couldn't prepare captions. Try again later."
                    ),
                    previous,
                    error=True,
                    error_code=code,
                    stage=stage,
                    retryable=retryable,
                )

    async def _publish_generation(self, record, video, language, payloads, vectors):
        dimension = self.vector_store.embed_dim
        if (
            len(vectors) != len(payloads)
            or len({p["chunk_index"] for p in payloads}) != len(payloads)
            or any(
                len(vector) != dimension or not all(map(math.isfinite, vector))
                for vector in vectors
            )
        ):
            raise VectorStoreError(
                "Replacement index has invalid embeddings.",
                code="EMBEDDING_DIMENSION_MISMATCH",
            )
        scope = (record.tenant_id, record.playlist_id, video.video_id)
        # Allocate the identifier before the blocking write so cancellation can
        # reconcile a completed stage even if its return value was discarded.
        version = uuid.uuid4().hex
        activated = False
        stage = "generation_registration"
        started = monotonic()
        try:
            await self._blocking(self.indexes.stage, *scope, version)
            self._log_stage(
                record, "GENERATION_REGISTERED", video.video_id, index_version=version
            )
            stage = "upload"
            for payload in payloads:
                payload.update(
                    index_version=version,
                    embedding_model=self.settings.gemini_embed_model,
                    embedding_dim=dimension,
                )
            await self._blocking(
                self.vector_store.upsert_chunks,
                payloads,
                vectors,
                tenant_id=record.tenant_id,
            )
            self._log_stage(
                record,
                "VECTORS_UPLOADED",
                video.video_id,
                index_version=version,
                count=len(payloads),
            )
            stage = "verification"
            actual = await self._blocking(
                self.vector_store.verify_generation, *scope, version, len(payloads)
            )
            self._log_stage(
                record,
                "GENERATION_VERIFIED",
                video.video_id,
                index_version=version,
                expected=len(payloads),
                actual=actual,
            )
            stage = "activation"
            updated = self._catalog_video(
                video,
                transcript_status="ready",
                chunk_count=len(payloads),
                language=language,
            )
            await self._blocking(self.indexes.activate, *scope[:2], updated, version)
            activated = True
            self._log_stage(
                record,
                "GENERATION_ACTIVATED",
                video.video_id,
                index_version=version,
                duration_ms=round((monotonic() - started) * 1000),
            )
        except Exception as exc:
            if not isinstance(exc, VectorStoreError):
                code = {
                    "activation": "INDEX_ACTIVATION_FAILED",
                    "verification": "INDEX_VERIFICATION_FAILED",
                    "upload": "QDRANT_UPSERT_FAILED",
                }.get(stage, "INTERNAL_ERROR")
                error = VectorStoreError("Caption generation failed.", code=code)
            else:
                error = exc
            error.stage = stage
            self._log_stage(
                record,
                "GENERATION_" + stage.upper() + "_FAILED",
                video.video_id,
                index_version=version,
                expected=len(payloads),
                actual=error.actual,
                fields=",".join(error.fields),
                provider_status=error.provider_status,
                error_code=error.code,
                duration_ms=round((monotonic() - started) * 1000),
            )
            if error is exc:
                raise
            raise error from exc
        finally:
            # A committed activation is protected by the staging-only condition.
            if not activated:
                try:
                    await self._blocking(self.indexes.abandon, *scope, version)
                except sqlite3.Error:
                    self._log_stage(
                        record,
                        "GENERATION_CLEANUP_DEFERRED",
                        video.video_id,
                        index_version=version,
                        error_code="SQLITE_UNAVAILABLE",
                    )

    @staticmethod
    def _catalog_video(video: VideoMetadata, **fields) -> PlaylistVideo:
        return PlaylistVideo(
            video_id=video.video_id,
            video_title=video.title,
            channel=video.channel,
            duration=video.duration,
            video_url=video.video_url,
            thumbnail=video.thumbnail,
            **fields,
        )

    async def _mark_ready(
        self,
        record: _JobRecord,
        idx: int,
        video: VideoMetadata,
        chunk_count: int,
        language: str | None,
        *,
        persist: bool = True,
    ) -> None:
        if persist:
            await self._blocking(
                self.catalog.save_video,
                record.tenant_id,
                record.playlist_id,
                self._catalog_video(
                    video,
                    transcript_status="ready",
                    chunk_count=chunk_count,
                    language=language,
                ),
            )
        async with self._lock:
            record.videos[idx] = VideoProgress(
                video_id=video.video_id,
                title=video.title,
                status="indexed",
                chunks_count=chunk_count,
                language=language,
            )
            record.updated_at = time()
            record.processed += 1
            record.indexed += 1

    async def _mark_skipped(
        self,
        record: _JobRecord,
        idx: int,
        video: VideoMetadata,
        reason: str,
        previous: PlaylistVideo | None,
        *,
        error: bool = False,
        error_code: str | None = None,
        stage: str | None = None,
        retryable: bool = False,
    ) -> None:
        if previous is None or previous.transcript_status != "ready":
            await self._blocking(
                self.catalog.save_video,
                record.tenant_id,
                record.playlist_id,
                self._catalog_video(
                    video,
                    transcript_status="error" if error else "unavailable",
                    transcript_note=reason,
                    transcript_retryable=retryable,
                ),
            )
        async with self._lock:
            record.videos[idx] = VideoProgress(
                video_id=video.video_id,
                title=video.title,
                status="failed" if error else "skipped",
                reason=reason,
                error_code=error_code or "TRANSCRIPT_UNAVAILABLE",
                stage=stage or "transcript",
                retryable=retryable,
                previous_captions_available=bool(
                    previous
                    and previous.transcript_status == "ready"
                    and previous.chunk_count
                ),
            )
            record.skipped.append(
                SkippedVideo(video_id=video.video_id, title=video.title, reason=reason)
            )
            record.updated_at = time()
            record.processed += 1
