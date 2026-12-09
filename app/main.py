from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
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
from app.services.health import Readiness
from app.services.http_security import ApiSecurityMiddleware
from app.services.ingest import IngestionManager, PlaylistBusy
from app.services.llm import (
    LLMError,
    LLMService,
    build_sources,
    not_found_message,
)
from app.services.rate_limiter import RateLimiter, client_identity
from app.services.service_error import ServiceError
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
        origin is not None
        and origin
        != (_get_settings(request).public_origin or str(request.base_url).rstrip("/"))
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
    template = request.scope["route"].path
    policy = {
        ("POST", "/api/chat"): "chat",
        ("POST", "/api/playlists/ingest"): "ingest",
        ("DELETE", "/api/playlists/{playlist_id}"): "delete",
        ("GET", "/api/jobs/{job_id}"): "job",
    }.get((request.method, template), "private")
    _limit(request, policy, workspace.tenant_id)
    return workspace


def _limit(request: Request, policy: str, identity: str) -> None:
    settings = _get_settings(request)
    if settings.rate_limit_enabled:
        request.state.rate_headers = request.app.state.rate_limiter.consume(
            policy,
            identity,
            getattr(settings, f"{policy}_rate_limit"),
            getattr(settings, f"{policy}_rate_window_seconds"),
        )


def _limit_auth(request: Request) -> None:
    _check_origin(request)
    settings = _get_settings(request)
    policy = request.url.path.rsplit("/", 1)[-1]
    _limit(request, policy, client_identity(request, settings.trusted_proxy_networks))


async def _chat_slot(
    request: Request, workspace: Annotated[Workspace, Depends(_signed_in)]
) -> AsyncIterator[None]:
    gate = request.app.state.chat_slots
    if gate.locked():
        raise ServiceError(
            503,
            "CHAT_BUSY",
            "Answers are busy. Try again shortly.",
            headers={"Retry-After": "3"},
        )
    async with gate:
        yield


def _check_credentials(request, operation, payload):
    gate = request.app.state.password_slots
    if not gate.acquire(blocking=False):
        raise ServiceError(
            503,
            "AUTH_BUSY",
            "Sign-in is busy. Try again shortly.",
            headers={"Retry-After": "2"},
        )
    try:
        return operation(payload.username, payload.password)
    finally:
        gate.release()


def _open_session(
    request: Request, response: Response, workspace: Workspace, settings: Settings
) -> AccountResponse:
    store = _workspace_store(request)
    token = store.create_session(
        workspace,
        settings.session_ttl_seconds,
        replace=request.cookies.get(SESSION_COOKIE),
    )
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


def _init_services(app: FastAPI, settings: Settings) -> set[str]:
    owned = set()
    if not hasattr(app.state, "embeddings"):
        owned.add("embeddings")
        app.state.embeddings = (
            EmbeddingService(
                api_key=settings.gemini_api_key,
                model=settings.gemini_embed_model,
                output_dimensionality=settings.embed_dim,
            )
            if settings.gemini_api_key.strip()
            else None
        )
    if not hasattr(app.state, "vector_store"):
        owned.add("vector_store")
        app.state.vector_store = (
            QdrantVectorStore(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                collection_name=settings.qdrant_collection,
                embed_dim=settings.embed_dim,
            )
            if settings.qdrant_url.strip() and settings.qdrant_api_key.strip()
            else None
        )
    if not hasattr(app.state, "llm"):
        owned.add("llm")
        app.state.llm = (
            LLMService(
                api_key=settings.groq_api_key,
                model=settings.groq_model,
            )
            if settings.groq_api_key.strip()
            else None
        )
    if not hasattr(app.state, "ingestion_manager"):
        owned.add("ingestion_manager")
        app.state.ingestion_manager = IngestionManager(
            embeddings=app.state.embeddings,
            vector_store=app.state.vector_store,
            catalog=app.state.workspace_store,
            default_max_videos=settings.max_playlist_videos,
            concurrency=settings.ingest_concurrency,
            settings=settings,
        )

    return owned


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
        settings = settings_override or Settings()
        app.state.settings = settings
        if not hasattr(app.state, "workspace_store"):
            app.state.workspace_store = await asyncio.to_thread(
                WorkspaceStore, settings.workspace_db_path
            )
        owned = _init_services(app, settings)

        manager = app.state.ingestion_manager
        manager._accepting = True
        app.state.password_slots = BoundedSemaphore(
            settings.max_concurrent_password_checks
        )
        app.state.chat_slots = asyncio.Semaphore(settings.max_concurrent_chat_requests)
        app.state.rate_limiter = RateLimiter(app.state.workspace_store)
        app.state.readiness = Readiness(
            settings, app.state.workspace_store, app.state.vector_store
        )
        await asyncio.to_thread(manager.quota.recover)
        await asyncio.to_thread(manager.quota.cleanup)
        if manager.indexes:
            await asyncio.to_thread(manager.indexes.recover)

        async def bootstrap_collection():
            try:
                await manager._ensure_collection()
            except VectorStoreError as exc:
                logger.warning(
                    "QDRANT_BOOTSTRAP_FAILED stage=%s error_code=%s provider_status=%s fields=%s",
                    exc.phase,
                    exc.code,
                    exc.provider_status,
                    ",".join(exc.fields),
                )

        bootstrap_task = None
        if (
            verify_collection_on_startup
            and settings.keys_configured()["gemini_api_key"]
            and app.state.vector_store is not None
        ):
            bootstrap_task = asyncio.create_task(bootstrap_collection())
            await asyncio.wait(
                {bootstrap_task}, timeout=settings.health_check_timeout_seconds
            )

        stop_cleanup = asyncio.Event()

        async def periodic(operation):
            while not stop_cleanup.is_set():
                try:
                    await operation()
                    manager.prune()
                except (sqlite3.Error, VectorStoreError):
                    logger.warning("Periodic workspace cleanup failed.")
                try:
                    await asyncio.wait_for(
                        stop_cleanup.wait(), settings.job_cleanup_interval_seconds
                    )
                except TimeoutError:
                    continue

        cleanup_tasks = {
            asyncio.create_task(periodic(manager.maintenance)),
            asyncio.create_task(periodic(manager.cleanup_indexes)),
        }
        if bootstrap_task is not None:
            cleanup_tasks.add(bootstrap_task)
        try:
            yield
        finally:
            stop_cleanup.set()
            drained = await manager.shutdown()
            _, pending_cleanup = await asyncio.wait(
                cleanup_tasks, timeout=settings.job_shutdown_timeout_seconds
            )
            if (
                drained
                and not pending_cleanup
                and not app.state.readiness.check_in_progress()
            ):
                for name in owned:
                    service = getattr(app.state, name)
                    if service is not None and hasattr(service, "close"):
                        await asyncio.to_thread(service.close)
                    delattr(app.state, name)

    application = FastAPI(
        title="PlayTube — YouTube Playlist RAG Analyser",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(ApiSecurityMiddleware)

    @application.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> Response:
        return JSONResponse(
            {"error": exc.body}, status_code=exc.status, headers=exc.headers
        )

    @application.exception_handler(sqlite3.Error)
    async def database_error(request: Request, exc: sqlite3.Error) -> Response:
        logger.warning("A workspace database operation failed.")
        return JSONResponse(
            {
                "error": {
                    "code": "STORAGE_UNAVAILABLE",
                    "message": "Workspaces are temporarily unavailable.",
                }
            },
            status_code=503,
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
        return JSONResponse(
            {"detail": "Check the request fields and try again."}, status_code=422
        )

    @application.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "landing.html")

    @application.get("/workspace", include_in_schema=False)
    async def workspace_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.post(
        "/api/auth/signup",
        response_model=AccountResponse,
        dependencies=[Depends(_limit_auth)],
    )
    def signup(
        payload: AccountCredentials, request: Request, response: Response
    ) -> AccountResponse:
        _check_origin(request)
        settings = _get_settings(request)
        if not settings.allow_signup:
            raise HTTPException(403, "New accounts are currently closed.")
        workspace = _check_credentials(
            request, _workspace_store(request).signup, payload
        )
        if workspace is None:
            raise HTTPException(409, "That username is already taken.")
        return _open_session(request, response, workspace, settings)

    @application.post(
        "/api/auth/login",
        response_model=AccountResponse,
        dependencies=[Depends(_limit_auth)],
    )
    def login(
        payload: AccountCredentials, request: Request, response: Response
    ) -> AccountResponse:
        _check_origin(request)
        workspace = _check_credentials(
            request, _workspace_store(request).authenticate, payload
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
        )

    @application.get("/api/health/live")
    async def live():
        return {"status": "alive"}

    @application.get("/api/health/ready")
    async def ready(request: Request):
        result = await request.app.state.readiness.get()
        return JSONResponse(
            result, status_code=200 if result["status"] == "ready" else 503
        )

    @application.get("/api/usage")
    def usage(request: Request, workspace: Annotated[Workspace, Depends(_signed_in)]):
        return request.app.state.ingestion_manager.quota.usage(workspace.tenant_id)

    @application.post(
        "/api/playlists/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def ingest_playlist(
        payload: IngestRequest,
        request: Request,
        manager: Annotated[IngestionManager, Depends(_get_ingestion_manager)],
        workspace: Annotated[Workspace, Depends(_signed_in)],
    ) -> IngestResponse:
        try:
            return await manager.submit(
                url=payload.url,
                force=payload.force,
                max_videos=payload.max_videos,
                idempotency_key=request.headers.get("idempotency-key"),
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
        job = await manager.job_status(job_id, tenant_id=workspace.tenant_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Import not found in your workspace.",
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
            logger.warning("Playlist could not be deleted.")
            raise HTTPException(
                503, "Could not remove this playlist. Try again later."
            ) from exc
        if not deleted:
            raise HTTPException(404, "Playlist not found in your workspace.")
        return DeletePlaylistResponse(playlist_id=playlist_id, deleted=True)

    @application.post(
        "/api/chat", response_model=ChatResponse, dependencies=[Depends(_chat_slot)]
    )
    async def chat(
        payload: ChatRequest,
        request: Request,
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

        await asyncio.to_thread(
            request.app.state.ingestion_manager.quota.consume_chat, workspace.tenant_id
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

        if settings.missing_required_keys():
            raise HTTPException(503, "Answers are temporarily unavailable.")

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
            indexes = request.app.state.ingestion_manager.indexes
            if indexes:
                retrieved = await asyncio.to_thread(
                    indexes.search,
                    query_vector,
                    workspace.tenant_id,
                    payload.playlist_id,
                    payload.video_id,
                    payload.top_k,
                )
            else:
                retrieved = await asyncio.to_thread(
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
            for name, value in getattr(request.state, "rate_headers", {}).items():
                if name not in response.headers:
                    response.headers[name] = value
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

    iterator = llm.stream_answer(question=question, chunks=chunks, history=history)
    sentinel = object()
    full_parts: list[str] = []
    size = 0
    step = None
    try:
        while True:
            step = asyncio.create_task(asyncio.to_thread(next, iterator, sentinel))
            delta = await asyncio.shield(step)
            if delta is sentinel:
                break
            size += len(delta)
            if size > 65536:
                raise LLMError("Streaming output exceeds the response limit.")
            full_parts.append(delta)
            yield _format_sse("token", {"delta": delta})
    except Exception:  # noqa: BLE001 -- the response has already started
        logger.warning("Could not stream an answer.")
        yield _format_sse("error", {"detail": "Answers are temporarily unavailable."})
        return
    finally:
        if step is not None and not step.done():
            # The provider read can still be in progress after client disconnect.
            async def close_after_read():
                await asyncio.gather(step, return_exceptions=True)
                await asyncio.to_thread(iterator.close)

            asyncio.create_task(close_after_read())
        else:
            await asyncio.to_thread(iterator.close)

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
