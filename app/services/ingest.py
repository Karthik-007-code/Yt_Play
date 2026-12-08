from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field

from app.schemas import (
    IngestResponse,
    JobStatusResponse,
    PlaylistVideo,
    SkippedVideo,
    VideoProgress,
)
from app.services.chunker import chunk_transcript
from app.services.embeddings import EmbeddingError, EmbeddingService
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
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.catalog = catalog
        self.default_max_videos = default_max_videos
        self.concurrency = concurrency
        self._jobs: dict[str, _JobRecord] = {}
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()
        self._active: set[tuple[str, str]] = set()
        self._workers = asyncio.Semaphore(concurrency)
        self._collection_lock = asyncio.Lock()
        self._collection_ready = False

    def _claim(self, tenant_id: str, playlist_id: str) -> tuple[str, str]:
        key = (tenant_id, playlist_id)
        if key in self._active:
            raise PlaylistBusy(
                "This playlist is being updated. Try again when it's finished."
            )
        self._active.add(key)
        return key

    async def delete_playlist(self, tenant_id: str, playlist_id: str) -> bool:
        key = self._claim(tenant_id, playlist_id)
        try:
            videos = await asyncio.to_thread(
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
                await asyncio.to_thread(
                    self.vector_store.delete_playlist, playlist_id, tenant_id=tenant_id
                )
            return await asyncio.to_thread(
                self.catalog.delete_playlist, tenant_id, playlist_id
            )
        finally:
            self._active.discard(key)

    async def _ensure_collection(self) -> None:
        async with self._collection_lock:
            if not self._collection_ready:
                await asyncio.to_thread(self.vector_store.ensure_collection)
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
        parsed = parse_youtube_url(url)
        limit = min(max_videos or self.default_max_videos, self.default_max_videos)
        key = self._claim(tenant_id, parsed.playlist_id)
        job_id = str(uuid.uuid4())
        record = _JobRecord(
            job_id=job_id,
            tenant_id=tenant_id,
            playlist_id=parsed.playlist_id,
            status="queued",
        )
        self._jobs[job_id] = record

        task = asyncio.create_task(self._run_job(record, parsed, force, limit))
        self._tasks.add(task)

        def finished(completed: asyncio.Task[None]) -> None:
            self._tasks.discard(completed)
            self._active.discard(key)

        task.add_done_callback(finished)

        return IngestResponse(job_id=job_id, playlist_id=parsed.playlist_id)

    def get_job(self, job_id: str, *, tenant_id: str) -> JobStatusResponse | None:
        """Return current job progress snapshot or None if unknown."""
        record = self._jobs.get(job_id)
        return (
            record.to_schema()
            if record is not None and record.tenant_id == tenant_id
            else None
        )

    async def _run_job(
        self,
        record: _JobRecord,
        parsed: ParsedYouTubeURL,
        force: bool,
        max_videos: int,
    ) -> None:
        record.status = "running"
        try:
            try:
                async with self._workers:
                    playlist = await asyncio.to_thread(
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
            previous = await asyncio.to_thread(
                self.catalog.list_videos, record.tenant_id, playlist.playlist_id
            )
            existing = {v.video_id: v for v in previous}
            await asyncio.to_thread(
                self.catalog.save_playlist,
                record.tenant_id,
                playlist.playlist_id,
                playlist.title,
                [self._catalog_video(v) for v in playlist.videos],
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

            await asyncio.gather(
                *(
                    self._process_video(
                        record=record,
                        idx=idx,
                        playlist=playlist,
                        video=video,
                        force=force,
                        previous=existing.get(video.video_id),
                    )
                    for idx, video in enumerate(playlist.videos)
                )
            )
            record.status = "done"
            logger.info(
                "Ingestion job %s completed: playlist=%s total=%d indexed=%d skipped=%d",
                record.job_id,
                record.playlist_id,
                record.total_videos,
                record.indexed,
                len(record.skipped),
            )
        except YouTubeFetchError:
            logger.exception("Ingestion job %s failed", record.job_id)
            record.status = "failed"
            record.error = "Could not load this playlist from YouTube. Check the link and try again."
        except Exception:
            logger.exception("Unexpected error in ingestion job %s", record.job_id)
            record.status = "failed"
            record.error = "Could not add this playlist. Try again later."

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

                transcript = await asyncio.to_thread(fetch_transcript, video.video_id)
                chunks = chunk_transcript(transcript.segments)
                if not chunks:
                    await self._mark_skipped(
                        record,
                        idx,
                        video,
                        "Transcript contained no usable text",
                        previous,
                    )
                    return

                await self._ensure_collection()
                texts = [chunk.text for chunk in chunks]
                vectors = await asyncio.to_thread(
                    self.embeddings.embed_documents, texts
                )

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

                if force or (previous and previous.transcript_status == "error"):
                    await asyncio.to_thread(
                        self.vector_store.delete_video_chunks,
                        video.video_id,
                        playlist_id=playlist.playlist_id,
                        tenant_id=record.tenant_id,
                    )
                    # A failure after deletion must not claim that answers still work.
                    previous = None
                    await asyncio.to_thread(
                        self.catalog.save_video,
                        record.tenant_id,
                        record.playlist_id,
                        self._catalog_video(video),
                    )

                await asyncio.to_thread(
                    self.vector_store.upsert_chunks,
                    payloads,
                    vectors,
                    tenant_id=record.tenant_id,
                )
                await self._mark_ready(
                    record, idx, video, len(chunks), transcript.language_code
                )

            except TranscriptSkippedError:
                await self._mark_skipped(
                    record, idx, video, "No readable captions available", previous
                )
            except (EmbeddingError, VectorStoreError):
                logger.exception(
                    "Service error preparing captions for %s", video.video_id
                )
                await self._mark_skipped(
                    record,
                    idx,
                    video,
                    "Couldn't prepare captions. Try again later.",
                    previous,
                    error=True,
                )
            except Exception:
                logger.exception(
                    "Unexpected error preparing captions for %s", video.video_id
                )
                await self._mark_skipped(
                    record,
                    idx,
                    video,
                    "Couldn't prepare captions. Try again later.",
                    previous,
                    error=True,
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
    ) -> None:
        await asyncio.to_thread(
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
    ) -> None:
        if previous is None or previous.transcript_status != "ready":
            await asyncio.to_thread(
                self.catalog.save_video,
                record.tenant_id,
                record.playlist_id,
                self._catalog_video(
                    video,
                    transcript_status="error" if error else "unavailable",
                    transcript_note=reason,
                ),
            )
        async with self._lock:
            record.videos[idx] = VideoProgress(
                video_id=video.video_id,
                title=video.title,
                status="skipped",
                reason=reason,
            )
            record.skipped.append(
                SkippedVideo(video_id=video.video_id, title=video.title, reason=reason)
            )
            record.processed += 1
