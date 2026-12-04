from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field

from app.schemas import IngestResponse, JobStatusResponse, SkippedVideo, VideoProgress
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

logger = logging.getLogger(__name__)


@dataclass
class _JobRecord:
    job_id: str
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
        default_max_videos: int = 50,
        concurrency: int = 3,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.default_max_videos = default_max_videos
        self.concurrency = concurrency
        self._jobs: dict[str, _JobRecord] = {}
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()

    def start_ingest(
        self,
        url: str,
        force: bool = False,
        max_videos: int | None = None,
    ) -> IngestResponse:
        """Validate YouTube URL, create background job, and return job_id immediately."""
        parsed = parse_youtube_url(url)
        limit = max_videos if max_videos is not None else self.default_max_videos
        job_id = str(uuid.uuid4())
        record = _JobRecord(
            job_id=job_id,
            playlist_id=parsed.playlist_id,
            status="queued",
        )
        self._jobs[job_id] = record

        task = asyncio.create_task(self._run_job(record, parsed, force, limit))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

        return IngestResponse(job_id=job_id, playlist_id=parsed.playlist_id)

    def get_job(self, job_id: str) -> JobStatusResponse | None:
        """Return current job progress snapshot or None if unknown."""
        record = self._jobs.get(job_id)
        return record.to_schema() if record is not None else None

    async def _run_job(
        self,
        record: _JobRecord,
        parsed: ParsedYouTubeURL,
        force: bool,
        max_videos: int,
    ) -> None:
        record.status = "running"
        try:
            await asyncio.to_thread(self.vector_store.ensure_collection)
            playlist: PlaylistMetadata = await asyncio.to_thread(
                list_playlist_videos, parsed, max_videos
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

            semaphore = asyncio.Semaphore(self.concurrency)
            await asyncio.gather(
                *(
                    self._process_video(
                        record=record,
                        idx=idx,
                        playlist=playlist,
                        video=video,
                        force=force,
                        semaphore=semaphore,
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
        except (YouTubeFetchError, VectorStoreError, EmbeddingError) as exc:
            logger.exception("Ingestion job %s failed", record.job_id)
            record.status = "failed"
            record.error = str(exc)
        except Exception as exc:
            logger.exception("Unexpected error in ingestion job %s", record.job_id)
            record.status = "failed"
            record.error = f"Unexpected ingestion error: {exc}"

    async def _process_video(
        self,
        record: _JobRecord,
        idx: int,
        playlist: PlaylistMetadata,
        video: VideoMetadata,
        force: bool,
        semaphore: asyncio.Semaphore,
    ) -> None:
        async with semaphore:
            record.videos[idx] = VideoProgress(
                video_id=video.video_id,
                title=video.title,
                status="processing",
            )

            try:
                if video.unavailable_reason:
                    await self._mark_skipped(record, idx, video, video.unavailable_reason)
                    return

                if not force:
                    already = await asyncio.to_thread(
                        self.vector_store.is_video_indexed,
                        playlist.playlist_id,
                        video.video_id,
                    )
                    if already:
                        async with self._lock:
                            record.videos[idx] = VideoProgress(
                                video_id=video.video_id,
                                title=video.title,
                                status="indexed",
                                reason="Already indexed",
                            )
                            record.processed += 1
                            record.indexed += 1
                        return

                transcript = await asyncio.to_thread(fetch_transcript, video.video_id)
                chunks = chunk_transcript(transcript.segments)
                if not chunks:
                    await self._mark_skipped(
                        record, idx, video, "Transcript contained no usable text"
                    )
                    return

                texts = [chunk.text for chunk in chunks]
                vectors = await asyncio.to_thread(self.embeddings.embed_documents, texts)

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

                if force:
                    await asyncio.to_thread(
                        self.vector_store.delete_video_chunks, video.video_id
                    )

                await asyncio.to_thread(
                    self.vector_store.upsert_chunks, payloads, vectors
                )

                async with self._lock:
                    record.videos[idx] = VideoProgress(
                        video_id=video.video_id,
                        title=video.title,
                        status="indexed",
                        chunks_count=len(chunks),
                        language=transcript.language_code,
                    )
                    record.processed += 1
                    record.indexed += 1

            except TranscriptSkippedError as exc:
                await self._mark_skipped(record, idx, video, exc.reason)
            except (EmbeddingError, VectorStoreError) as exc:
                logger.warning(
                    "Service error indexing video %s (%s): %s",
                    video.video_id,
                    video.title,
                    exc,
                )
                await self._mark_skipped(record, idx, video, str(exc))
            except Exception as exc:
                logger.exception(
                    "Unexpected error indexing video %s (%s)",
                    video.video_id,
                    video.title,
                )
                await self._mark_skipped(
                    record, idx, video, f"Unexpected error: {type(exc).__name__}"
                )

    async def _mark_skipped(
        self,
        record: _JobRecord,
        idx: int,
        video: VideoMetadata,
        reason: str,
    ) -> None:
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
