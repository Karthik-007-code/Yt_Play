from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.schemas import (
    AccountCredentials,
    AccountResponse,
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
from app.services.ingest import IngestionManager, PlaylistBusy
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
from app.workspaces import Workspace, WorkspaceStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("playtube")

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SESSION_COOKIE = "playtube_session"


def _check_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site") == "cross-site" or (
        origin is not None and origin.rstrip("/") != str(request.base_url).rstrip("/")
    ):
        raise HTTPException(403, "Open PlayTube directly to use this action.")


def _workspace_store(request: Request) -> WorkspaceStore:
    return request.app.state.workspace_store


def _signed_in(request: Request) -> Workspace:
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        _check_origin(request)
    workspace = _workspace_store(request).resolve_session(
        request.cookies.get(SESSION_COOKIE)
    )
    if workspace is None:
        raise HTTPException(401, "Sign in to open your workspace.")
    return workspace


def _open_session(
    request: Request, response: Response, workspace: Workspace, settings: Settings
) -> AccountResponse:
    store = _workspace_store(request)
    store.revoke_session(request.cookies.get(SESSION_COOKIE))
    token = store.create_session(workspace, settings.session_ttl_seconds)
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.session_secure or request.url.scheme == "https",
        samesite="strict",
    )
    response.headers["Cache-Control"] = "no-store"
    return AccountResponse(username=workspace.username)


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
            catalog=app.state.workspace_store,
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
        if not hasattr(app.state, "workspace_store"):
            app.state.workspace_store = WorkspaceStore(settings.workspace_db_path)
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

    @application.exception_handler(RequestValidationError)
    async def safe_validation_error(
        request: Request, exc: RequestValidationError
    ) -> Response:
        if request.url.path in {"/api/auth/signup", "/api/auth/login"}:
            return JSONResponse(
                {"detail": "Use a valid username and a password of 12–128 characters."},
                status_code=422,
            )
        return await request_validation_exception_handler(request, exc)

    @application.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "landing.html")

    @application.get("/workspace", include_in_schema=False)
    async def workspace_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.post("/api/auth/signup", response_model=AccountResponse)
    def signup(
        payload: AccountCredentials, request: Request, response: Response
    ) -> AccountResponse:
        _check_origin(request)
        settings = _get_settings(request)
        if not settings.allow_signup:
            raise HTTPException(403, "New accounts are currently closed.")
        workspace = _workspace_store(request).signup(payload.username, payload.password)
        if workspace is None:
            raise HTTPException(409, "That username is already taken.")
        return _open_session(request, response, workspace, settings)

    @application.post("/api/auth/login", response_model=AccountResponse)
    def login(
        payload: AccountCredentials, request: Request, response: Response
    ) -> AccountResponse:
        _check_origin(request)
        workspace = _workspace_store(request).authenticate(
            payload.username, payload.password
        )
        if workspace is None:
            raise HTTPException(401, "Incorrect username or password.")
        return _open_session(request, response, workspace, _get_settings(request))

    @application.get("/api/auth/me", response_model=AccountResponse)
    def me(
        workspace: Annotated[Workspace, Depends(_signed_in)], response: Response
    ) -> AccountResponse:
        response.headers["Cache-Control"] = "no-store"
        return AccountResponse(username=workspace.username)

    @application.post("/api/auth/logout")
    def logout(request: Request, response: Response) -> dict[str, bool]:
        _check_origin(request)
        _workspace_store(request).revoke_session(request.cookies.get(SESSION_COOKIE))
        response.delete_cookie(
            SESSION_COOKIE,
            httponly=True,
            samesite="strict",
            secure=_get_settings(request).session_secure
            or request.url.scheme == "https",
        )
        response.headers["Cache-Control"] = "no-store"
        return {"ok": True}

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
        workspace: Annotated[Workspace, Depends(_signed_in)],
    ) -> IngestResponse:
        try:
            return manager.start_ingest(
                url=payload.url,
                force=payload.force,
                max_videos=payload.max_videos,
                tenant_id=workspace.tenant_id,
            )
        except PlaylistBusy as exc:
            raise HTTPException(409, str(exc)) from exc
        except YouTubeURLError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @application.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job_status(
        job_id: str,
        manager: Annotated[IngestionManager, Depends(_get_ingestion_manager)],
        workspace: Annotated[Workspace, Depends(_signed_in)],
    ) -> JobStatusResponse:
        job = manager.get_job(job_id, tenant_id=workspace.tenant_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Ingestion job '{job_id}' not found.",
            )
        return job

    @application.get("/api/playlists", response_model=list[PlaylistSummary])
    def list_playlists(
        workspace: Annotated[Workspace, Depends(_signed_in)],
        catalog: Annotated[WorkspaceStore, Depends(_workspace_store)],
    ) -> list[PlaylistSummary]:
        return catalog.list_playlists(workspace.tenant_id)

    @application.get(
        "/api/playlists/{playlist_id}/videos", response_model=list[PlaylistVideo]
    )
    def list_playlist_videos_endpoint(
        playlist_id: str,
        workspace: Annotated[Workspace, Depends(_signed_in)],
        catalog: Annotated[WorkspaceStore, Depends(_workspace_store)],
    ) -> list[PlaylistVideo]:
        return catalog.list_videos(workspace.tenant_id, playlist_id)

    @application.delete(
        "/api/playlists/{playlist_id}", response_model=DeletePlaylistResponse
    )
    async def delete_playlist_endpoint(
        playlist_id: str,
        workspace: Annotated[Workspace, Depends(_signed_in)],
        manager: Annotated[IngestionManager, Depends(_get_ingestion_manager)],
    ) -> DeletePlaylistResponse:
        try:
            deleted = await manager.delete_playlist(workspace.tenant_id, playlist_id)
        except PlaylistBusy as exc:
            raise HTTPException(409, str(exc)) from exc
        except VectorStoreError as exc:
            logger.warning("Playlist could not be deleted: %s", exc)
            raise HTTPException(
                503, "Could not remove this playlist. Try again later."
            ) from exc
        if not deleted:
            raise HTTPException(404, "Playlist not found in your workspace.")
        return DeletePlaylistResponse(playlist_id=playlist_id, deleted=True)

    @application.post("/api/chat", response_model=ChatResponse)
    async def chat(
        payload: ChatRequest,
        settings: Annotated[Settings, Depends(_get_settings)],
        embeddings: Annotated[EmbeddingService, Depends(_get_embeddings)],
        vector_store: Annotated[QdrantVectorStore, Depends(_get_vector_store)],
        llm: Annotated[LLMService, Depends(_get_llm)],
        workspace: Annotated[Workspace, Depends(_signed_in)],
        catalog: Annotated[WorkspaceStore, Depends(_workspace_store)],
    ) -> Any:
        if len(payload.question) > settings.max_question_length:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Question exceeds maximum length of {settings.max_question_length} characters.",
            )

        videos = await asyncio.to_thread(
            catalog.list_videos, workspace.tenant_id, payload.playlist_id
        )
        ready_video_ids = {
            v.video_id
            for v in videos
            if v.transcript_status == "ready"
            and v.chunk_count
            and (not payload.video_id or v.video_id == payload.video_id)
        }
        if not ready_video_ids:
            no_sources = ChatResponse(
                answer=not_found_message(payload.question), sources=[], found=False
            )
            if payload.stream:
                return StreamingResponse(
                    _sse_single_response(no_sources), media_type="text/event-stream"
                )
            return no_sources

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
                detail="Transcript search is temporarily unavailable.",
            ) from exc

        try:
            retrieved: list[RetrievedChunk] = await asyncio.to_thread(
                vector_store.search,
                query_vector,
                payload.playlist_id,
                payload.video_id,
                payload.top_k,
                tenant_id=workspace.tenant_id,
                ready_video_ids=ready_video_ids,
            )
        except VectorStoreError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Transcript search is temporarily unavailable.",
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
                detail="Answers are temporarily unavailable.",
            ) from exc

        sources = build_sources(passing, answer)
        return ChatResponse(
            answer=answer,
            sources=sources,
            rewritten_question=rewritten,
            found=True,
        )

    @application.middleware("http")
    async def prevent_private_api_caching(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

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
            for delta in llm.stream_answer(
                question=question, chunks=chunks, history=history
            ):
                loop.call_soon_threadsafe(queue.put_nowait, ("token", delta))
            loop.call_soon_threadsafe(queue.put_nowait, ("eof", None))
        except (LLMError, RuntimeError, ValueError) as exc:
            logger.warning("Could not stream an answer: %s", exc)
            loop.call_soon_threadsafe(
                queue.put_nowait, ("error", "Answers are temporarily unavailable.")
            )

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
