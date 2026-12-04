from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.schemas import (
    ChatRequest,
    ChatResponse,
    DeletePlaylistResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    JobStatusResponse,
    PlaylistSummary,
    PlaylistVideo,
)
from app.services.embeddings import EmbeddingError, EmbeddingService
from app.services.ingest import IngestionManager
from app.services.llm import (
    LLMError,
    LLMService,
    build_sources,
    not_found_message,
)
from app.services.vector_store import (
    QdrantVectorStore,
    RetrievedChunk,
    VectorStoreError,
)
from app.services.youtube import YouTubeURLError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("playtube")

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"


def _init_services(app: FastAPI, settings: Settings) -> None:
    if not hasattr(app.state, "embeddings"):
        app.state.embeddings = EmbeddingService(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embed_model,
            output_dimensionality=settings.embed_dim,
        )
    if not hasattr(app.state, "vector_store"):
        app.state.vector_store = QdrantVectorStore(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            collection_name=settings.qdrant_collection,
            embed_dim=settings.embed_dim,
        )
    if not hasattr(app.state, "llm"):
        app.state.llm = LLMService(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
        )
    if not hasattr(app.state, "ingestion_manager"):
        app.state.ingestion_manager = IngestionManager(
            embeddings=app.state.embeddings,
            vector_store=app.state.vector_store,
            default_max_videos=settings.max_playlist_videos,
            concurrency=settings.ingest_concurrency,
        )


def _get_settings(request: Request) -> Settings:
    if hasattr(request.app.state, "settings"):
        return request.app.state.settings
    return get_settings()


def _get_vector_store(request: Request) -> QdrantVectorStore:
    return request.app.state.vector_store


def _get_embeddings(request: Request) -> EmbeddingService:
    return request.app.state.embeddings


def _get_llm(request: Request) -> LLMService:
    return request.app.state.llm


def _get_ingestion_manager(request: Request) -> IngestionManager:
    return request.app.state.ingestion_manager


def create_app(
    settings_override: Settings | None = None,
    verify_collection_on_startup: bool = True,
) -> FastAPI:
    """Create and configure the PlayTube FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = settings_override or get_settings()
        settings.validate_required_keys()
        app.state.settings = settings
        _init_services(app, settings)

        if verify_collection_on_startup:
            try:
                await asyncio.to_thread(app.state.vector_store.ensure_collection)
            except VectorStoreError as exc:
                logger.error("Qdrant startup check failed: %s", exc)
        yield

    application = FastAPI(
        title="PlayTube — YouTube Playlist RAG Analyser",
        version="0.1.0",
        lifespan=lifespan,
    )

    if settings_override is not None:
        application.state.settings = settings_override
        if settings_override.cors_origins:
            application.add_middleware(
                CORSMiddleware,
                allow_origins=settings_override.cors_origins,
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )

    @application.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/api/health", response_model=HealthResponse)
    async def health(
        settings: Annotated[Settings, Depends(_get_settings)],
    ) -> HealthResponse:
        return HealthResponse(
            status="ok",
            keys_configured=settings.keys_configured(),
            groq_model=settings.groq_model,
            embed_model=settings.gemini_embed_model,
            embed_dim=settings.embed_dim,
            qdrant_collection=settings.qdrant_collection,
        )

    @application.post(
        "/api/playlists/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def ingest_playlist(
        payload: IngestRequest,
        manager: Annotated[IngestionManager, Depends(_get_ingestion_manager)],
    ) -> IngestResponse:
        try:
            return manager.start_ingest(
                url=payload.url,
                force=payload.force,
                max_videos=payload.max_videos,
            )
        except YouTubeURLError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @application.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job_status(
        job_id: str,
        manager: Annotated[IngestionManager, Depends(_get_ingestion_manager)],
    ) -> JobStatusResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Ingestion job '{job_id}' not found.",
            )
        return job

    @application.get("/api/playlists", response_model=list[PlaylistSummary])
    async def list_playlists(
        vector_store: Annotated[QdrantVectorStore, Depends(_get_vector_store)],
    ) -> list[PlaylistSummary]:
        try:
            await asyncio.to_thread(vector_store.ensure_collection)
            return await asyncio.to_thread(vector_store.list_playlists)
        except VectorStoreError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @application.get(
        "/api/playlists/{playlist_id}/videos",
        response_model=list[PlaylistVideo],
    )
    async def list_playlist_videos_endpoint(
        playlist_id: str,
        vector_store: Annotated[QdrantVectorStore, Depends(_get_vector_store)],
    ) -> list[PlaylistVideo]:
        try:
            return await asyncio.to_thread(vector_store.list_playlist_videos, playlist_id)
        except VectorStoreError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @application.delete(
        "/api/playlists/{playlist_id}",
        response_model=DeletePlaylistResponse,
    )
    async def delete_playlist_endpoint(
        playlist_id: str,
        vector_store: Annotated[QdrantVectorStore, Depends(_get_vector_store)],
    ) -> DeletePlaylistResponse:
        try:
            deleted = await asyncio.to_thread(vector_store.delete_playlist, playlist_id)
        except VectorStoreError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Playlist '{playlist_id}' was not found.",
            )
        return DeletePlaylistResponse(playlist_id=playlist_id, deleted=True)

    @application.post("/api/chat", response_model=ChatResponse)
    async def chat(
        payload: ChatRequest,
        settings: Annotated[Settings, Depends(_get_settings)],
        embeddings: Annotated[EmbeddingService, Depends(_get_embeddings)],
        vector_store: Annotated[QdrantVectorStore, Depends(_get_vector_store)],
        llm: Annotated[LLMService, Depends(_get_llm)],
    ) -> Any:
        if len(payload.question) > settings.max_question_length:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Question exceeds maximum length of {settings.max_question_length} characters.",
            )

        rewritten: str | None = None
        search_query = payload.question
        if payload.history:
            rewritten = await asyncio.to_thread(
                llm.rewrite_question, payload.question, payload.history
            )
            search_query = rewritten

        try:
            query_vector = await asyncio.to_thread(embeddings.embed_query, search_query)
        except EmbeddingError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        try:
            retrieved: list[RetrievedChunk] = await asyncio.to_thread(
                vector_store.search,
                query_vector,
                payload.playlist_id,
                payload.video_id,
                payload.top_k,
            )
        except VectorStoreError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        passing = [
            chunk for chunk in retrieved if chunk.score >= settings.relevance_threshold
        ]

        if not passing:
            not_found = ChatResponse(
                answer=not_found_message(payload.question),
                sources=[],
                rewritten_question=rewritten,
                found=False,
            )
            if payload.stream:
                return StreamingResponse(
                    _sse_single_response(not_found),
                    media_type="text/event-stream",
                )
            return not_found

        if payload.stream:
            return StreamingResponse(
                _sse_stream_chat(
                    llm=llm,
                    question=payload.question,
                    chunks=passing,
                    history=payload.history,
                    rewritten=rewritten,
                ),
                media_type="text/event-stream",
            )

        try:
            answer = await asyncio.to_thread(
                llm.generate_answer,
                payload.question,
                passing,
                payload.history,
            )
        except LLMError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        sources = build_sources(passing, answer)
        return ChatResponse(
            answer=answer,
            sources=sources,
            rewritten_question=rewritten,
            found=True,
        )

    if STATIC_DIR.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(STATIC_DIR)),
            name="static",
        )

    return application


def _format_sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _sse_single_response(response: ChatResponse) -> AsyncIterator[str]:
    yield _format_sse(
        "meta",
        {"rewritten_question": response.rewritten_question, "found": response.found},
    )
    yield _format_sse("token", {"delta": response.answer})
    yield _format_sse("done", response.model_dump())


async def _sse_stream_chat(
    llm: LLMService,
    question: str,
    chunks: list[RetrievedChunk],
    history: list[Any],
    rewritten: str | None,
) -> AsyncIterator[str]:
    yield _format_sse("meta", {"rewritten_question": rewritten, "found": True})

    queue: asyncio.Queue[tuple[str, str | None]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _producer() -> None:
        try:
            for delta in llm.stream_answer(question=question, chunks=chunks, history=history):
                loop.call_soon_threadsafe(queue.put_nowait, ("token", delta))
            loop.call_soon_threadsafe(queue.put_nowait, ("eof", None))
        except (LLMError, RuntimeError, ValueError) as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))

    producer_task = asyncio.create_task(asyncio.to_thread(_producer))
    full_parts: list[str] = []

    try:
        while True:
            kind, value = await queue.get()
            if kind == "token" and value is not None:
                full_parts.append(value)
                yield _format_sse("token", {"delta": value})
            elif kind == "error":
                yield _format_sse("error", {"detail": value or "Streaming error"})
                return
            elif kind == "eof":
                break
    finally:
        await producer_task

    answer = "".join(full_parts).strip()
    sources = build_sources(chunks, answer)
    done_payload = ChatResponse(
        answer=answer,
        sources=sources,
        rewritten_question=rewritten,
        found=True,
    )
    yield _format_sse("done", done_payload.model_dump())


app = create_app()
