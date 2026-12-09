from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep, time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.main import create_app
from app.migrations import MIGRATIONS
from app.schemas import PlaylistVideo
from app.services import ingest, quota_manager, rate_limiter
from app.services.chunker import TextChunk
from app.services.embeddings import EmbeddingError
from app.services.index_versions import IndexVersions
from app.services.quota_manager import QuotaManager
from app.services.rate_limiter import RateLimiter, client_identity
from app.services.service_error import ServiceError
from app.services.vector_store import QdrantVectorStore, VectorStoreError
from app.services.youtube import (
    PlaylistMetadata,
    TranscriptResult,
    TranscriptSegment,
    TranscriptSkippedError,
    VideoMetadata,
    YouTubeFetchError,
)
from app.workspaces import WorkspaceStore

VIDEO = "dQw4w9WgXcQ"
OTHER = "J---aiyznGQ"
URL = f"https://youtu.be/{VIDEO}"
PLAYLIST = f"video:{VIDEO}"
PASSWORD = "example valid password"


def settings(tmp_path, **overrides):
    values = {
        "workspace_db_path": str(tmp_path / "workspace.sqlite"),
        "gemini_api_key": "fixture-gemini",
        "groq_api_key": "fixture-groq",
        "qdrant_api_key": "fixture-qdrant",
        "qdrant_url": "http://localhost:6333",
        "embed_dim": 3,
    }
    return Settings(_env_file=None, **(values | overrides))


def second_client(app, primary):
    client = TestClient(app)
    # Exercise distinct cookies on the same server event loop and lifespan.
    client.portal = primary.portal
    return client


def signup(client, username="alice"):
    assert client.post(
        "/api/auth/signup", json={"username": username, "password": PASSWORD}
    ).is_success


def wait_job(client, identifier):
    deadline = monotonic() + 4
    while monotonic() < deadline:
        response = client.get(f"/api/jobs/{identifier}")
        assert response.status_code == 200
        body = response.json()
        if body["status"] in {"done", "failed", "cancelled"}:
            return body
        sleep(0.01)
    pytest.fail("Import never reached a terminal state")


def add(client, url=URL, **payload):
    response = client.post("/api/playlists/ingest", json={"url": url, **payload})
    assert response.status_code == 202, response.text
    return wait_job(client, response.json()["job_id"])


@pytest.fixture
def offline(monkeypatch):
    def metadata(parsed, limit):
        video_id = parsed.video_id or VIDEO
        return PlaylistMetadata(
            parsed.playlist_id,
            "Example",
            [
                VideoMetadata(
                    video_id,
                    "Example",
                    None,
                    50,
                    None,
                    f"https://www.youtube.com/watch?v={video_id}",
                ),
            ][:limit],
        )

    monkeypatch.setattr(ingest, "list_playlist_videos", metadata)
    monkeypatch.setattr(
        ingest,
        "fetch_transcript",
        lambda video: TranscriptResult(
            video,
            "en",
            False,
            [TranscriptSegment("A useful caption about PlayTube.", 5, 10)],
        ),
    )


@pytest.fixture
def local_vectors(monkeypatch):
    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            "isolated",
            vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE),
        )
        # Local Qdrant does not use keyword indexes. Keep its process-wide
        # warning available to the existing tests that verify index creation.
        monkeypatch.setattr(client, "create_payload_index", lambda **kwargs: None)
        yield QdrantVectorStore("", "", "isolated", 3, client=client)
    finally:
        client.close()


def app_with_vectors(config, vectors, embeddings=None):
    app = create_app(config, verify_collection_on_startup=False)
    app.state.vector_store = vectors
    app.state.embeddings = embeddings or SimpleNamespace(
        embed_documents=lambda texts: [[1.0, 0.0, 0.0] for _ in texts],
        embed_query=lambda text: [1.0, 0.0, 0.0],
    )
    app.state.llm = SimpleNamespace(
        generate_answer=lambda *args: "Caption answer [S1]."
    )
    return app


def test_rate_limit_is_atomic_and_expires(tmp_path, monkeypatch):
    limiter = RateLimiter(WorkspaceStore(tmp_path / "limits.sqlite"))
    now = [100.25]
    monkeypatch.setattr(rate_limiter, "time", lambda: now[0])

    def consume():
        try:
            return limiter.consume("chat", "tenant-a", 5, 60)
        except ServiceError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda _: consume(), range(24)))
    assert sum(isinstance(result, dict) for result in results) == 5
    rejected = next(result for result in results if isinstance(result, ServiceError))
    assert rejected.status == 429
    assert rejected.headers["Retry-After"] == "60"
    assert rejected.headers["X-RateLimit-Reset"] == "161"
    now[0] += 59.8
    assert consume().body["retry_after"] == 1
    assert limiter.consume("chat", "tenant-b", 5, 60)["X-RateLimit-Remaining"] == "4"
    now[0] += 0.2
    assert consume()["X-RateLimit-Remaining"] == "4"


def test_rate_limit_blocks_spoofing_before_password_work(
    tmp_path, local_vectors, monkeypatch
):
    app = app_with_vectors(settings(tmp_path, login_rate_limit=1), local_vectors)
    attempts = []
    with TestClient(app, client=("203.0.113.10", 1234)) as client:
        monkeypatch.setattr(
            app.state.workspace_store,
            "authenticate",
            lambda *args: attempts.append(args) or None,
        )
        for index, expected in enumerate((401, 429)):
            result = client.post(
                "/api/auth/login",
                json={"username": "alice", "password": PASSWORD},
                headers={"X-Forwarded-For": f"198.51.100.{index + 1}"},
            )
            assert result.status_code == expected
        assert len(attempts) == 1
        assert result.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
        assert result.headers["Retry-After"] == "60"
        assert result.headers["X-RateLimit-Remaining"] == "0"


def test_proxy_picks_first_untrusted_hop():
    class Headers:
        def getlist(self, header):
            return ["192.0.2.12, 198.51.100.93, 10.0.1.4"]

    request = SimpleNamespace(
        client=SimpleNamespace(host="10.0.0.1"), headers=Headers()
    )
    assert client_identity(request, ["10.0.0.0/8"]) == "198.51.100.93"
    assert client_identity(request, []) == "10.0.0.1"


def test_api_storage_failure_closes_rate_gate(tmp_path, local_vectors, monkeypatch):
    app = app_with_vectors(settings(tmp_path), local_vectors)
    with TestClient(app) as client:

        def fail(*args):
            raise sqlite3.OperationalError("sensitive database detail")

        monkeypatch.setattr(app.state.rate_limiter, "consume", fail)
        result = client.post(
            "/api/auth/login", json={"username": "alice", "password": PASSWORD}
        )
        assert result.status_code == 503
        assert result.json()["error"]["code"] == "STORAGE_UNAVAILABLE"
        assert "sensitive" not in result.text


def test_quota_atomic_reservations_and_recovery_across_midnight(tmp_path, monkeypatch):
    config = settings(
        tmp_path, daily_video_ingest_quota=3, max_active_jobs_per_tenant=10
    )
    catalog = WorkspaceStore(config.workspace_db_path)
    tenant = catalog.signup("alice", PASSWORD).tenant_id
    now = [quota_manager.DAY * 2 - 1]
    monkeypatch.setattr(quota_manager, "time", lambda: now[0])
    manager = QuotaManager(catalog, config)

    def reserve(index):
        try:
            manager.admit(tenant, f"p{index}", f"job{index}", URL, False, None, 2, None)
        except ServiceError as exc:
            assert exc.body["resource"] == "submitted_videos"

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(reserve, range(8)))
    assert manager.usage(tenant)["submitted_videos"]["reserved"] == 3
    assert manager.usage(tenant)["ingestion_jobs"]["used"] == 2
    restarted = QuotaManager(WorkspaceStore(config.workspace_db_path), config)
    assert restarted.usage(tenant)["submitted_videos"]["remaining"] == 0
    now[0] += 1
    assert restarted.usage(tenant)["submitted_videos"]["remaining"] == 3
    restarted.recover()
    assert restarted.usage(tenant)["active_jobs"]["used"] == 0
    now[0] -= 1
    assert restarted.usage(tenant)["submitted_videos"]["reserved"] == 0
    assert restarted.usage(tenant)["ingestion_jobs"]["used"] == 2


def test_usage_is_private_and_persistent(tmp_path, local_vectors):
    config = settings(tmp_path, daily_chat_quota=1)
    app = app_with_vectors(config, local_vectors)
    with TestClient(app) as alice:
        assert alice.get("/api/usage").status_code == 401
        signup(alice)
        payload = {"playlist_id": "empty", "question": "What is this?"}
        assert alice.post("/api/chat", json=payload).is_success
        rejection = alice.post("/api/chat", json=payload)
        assert rejection.status_code == 429
        assert rejection.json()["error"]["resource"] == "chat_requests"
        bob = second_client(app, alice)
        signup(bob, "bob")
        assert bob.get("/api/usage").json()["chat_requests"]["used"] == 0

    # A fresh client avoids using the in-memory Qdrant instance closed at shutdown.
    restarted = app_with_vectors(config, SimpleNamespace())
    with TestClient(restarted) as alice:
        assert alice.post(
            "/api/auth/login", json={"username": "alice", "password": PASSWORD}
        ).is_success
        assert alice.get("/api/usage").json()["chat_requests"]["used"] == 1


def test_idempotency_concurrent_replay_conflict_and_tenant_scope(
    tmp_path, offline, local_vectors
):
    app = app_with_vectors(settings(tmp_path, ingest_rate_limit=20), local_vectors)
    headers = {"Idempotency-Key": "shared-key"}
    with TestClient(app) as alice:
        signup(alice)

        def submit(url):
            response = alice.post(
                "/api/playlists/ingest", json={"url": url}, headers=headers
            )
            assert response.status_code == 202
            return response.json()["job_id"]

        with ThreadPoolExecutor(max_workers=6) as executor:
            ids = set(
                executor.map(
                    submit, [URL, f"https://www.youtube.com/watch?v={VIDEO}"] * 3
                )
            )
        assert len(ids) == 1
        original = ids.pop()
        assert wait_job(alice, original)["status"] == "done"
        conflict = alice.post(
            "/api/playlists/ingest", json={"url": URL, "force": True}, headers=headers
        )
        assert conflict.status_code == 409
        assert alice.get("/api/usage").json()["ingestion_jobs"]["used"] == 1
        bob = second_client(app, alice)
        signup(bob, "bob")
        response = bob.post("/api/playlists/ingest", json={"url": URL}, headers=headers)
        assert response.status_code == 202 and response.json()["job_id"] != original
        assert bob.get(f"/api/jobs/{original}").status_code == 404
        assert wait_job(bob, response.json()["job_id"])["status"] == "done"


def test_idempotent_interrupted_job_resolves_then_expires(
    tmp_path, monkeypatch, local_vectors
):
    config = settings(
        tmp_path, idempotency_ttl_seconds=5, failed_job_retention_seconds=5
    )
    store = WorkspaceStore(config.workspace_db_path)
    tenant = store.signup("alice", PASSWORD).tenant_id
    quotas = QuotaManager(store, config)
    now = [time()]
    monkeypatch.setattr(quota_manager, "time", lambda: now[0])
    canonical = f"https://www.youtube.com/watch?v={VIDEO}"
    quotas.admit(tenant, PLAYLIST, "interrupted", canonical, False, None, 1, "retry")
    app = app_with_vectors(config, local_vectors)
    with TestClient(app) as client:
        assert client.post(
            "/api/auth/login", json={"username": "alice", "password": PASSWORD}
        ).is_success
        replay = client.post(
            "/api/playlists/ingest",
            json={"url": URL},
            headers={"Idempotency-Key": "retry"},
        )
        assert replay.json()["job_id"] == "interrupted"
        assert wait_job(client, "interrupted")["error_code"] == "JOB_INTERRUPTED"
        assert client.get("/api/usage").json()["submitted_videos"]["reserved"] == 0
        now[0] += 6
        quotas.cleanup()
        assert client.get("/api/jobs/interrupted").status_code == 404
        with store._db() as conn:
            assert conn.execute("SELECT COUNT(*) FROM idempotency").fetchone()[0] == 0


def test_health_cached_and_sanitized(tmp_path, local_vectors, monkeypatch):
    app = app_with_vectors(settings(tmp_path), local_vectors)
    checked = []
    with TestClient(app) as client:

        def verify():
            checked.append(True)

        monkeypatch.setattr(local_vectors, "check_collection", verify)
        assert client.get("/api/health/live").json() == {"status": "alive"}
        assert not checked
        first = client.get("/api/health/ready")
        assert first.status_code == 200
        assert first.json()["checks"] == {
            "gemini": "configured",
            "groq": "configured",
            "sqlite": "verified",
            "qdrant": "verified",
        }
        client.get("/api/health/ready")
        assert len(checked) == 1

        def fail():
            raise RuntimeError("fixture-groq hidden details")

        monkeypatch.setattr(local_vectors, "check_collection", fail)
        app.state.readiness._expires = 0
        result = client.get("/api/health/ready")
        assert result.status_code == 503 and "fixture-groq" not in result.text


def test_readiness_timeout_and_single_flight(tmp_path, local_vectors, monkeypatch):
    app = app_with_vectors(
        settings(tmp_path, health_check_timeout_seconds=1), local_vectors
    )
    release = threading.Event()
    calls = []

    def block():
        calls.append(True)
        release.wait(5)

    monkeypatch.setattr(local_vectors, "check_collection", block)
    with TestClient(app) as client:
        try:
            start = monotonic()
            result = client.get("/api/health/ready")
            assert 0.8 <= monotonic() - start < 2
            assert result.json()["checks"]["qdrant"] == "timeout"
            app.state.readiness._expires = 0
            assert client.get("/api/health/ready").status_code == 503
            assert len(calls) == 1
        finally:
            release.set()


def test_submission_backpressure_and_deletion_lock(
    tmp_path, local_vectors, offline, monkeypatch
):
    app = app_with_vectors(
        settings(
            tmp_path,
            ingest_concurrency=1,
            max_global_queued_jobs=1,
            max_active_jobs_per_tenant=1,
        ),
        local_vectors,
    )
    entered = threading.Event()
    release = threading.Event()
    metadata = ingest.list_playlist_videos

    def block(*args):
        entered.set()
        assert release.wait(5)
        return metadata(*args)

    monkeypatch.setattr(ingest, "list_playlist_videos", block)
    with TestClient(app) as alice:
        signup(alice)
        bob = second_client(app, alice)
        signup(bob, "bob")
        try:
            first = alice.post("/api/playlists/ingest", json={"url": URL}).json()[
                "job_id"
            ]
            assert entered.wait(2)
            assert alice.delete(f"/api/playlists/{PLAYLIST}").status_code == 409
            assert (
                alice.post(
                    "/api/playlists/ingest", json={"url": f"https://youtu.be/{OTHER}"}
                ).status_code
                == 429
            )
            queued = bob.post("/api/playlists/ingest", json={"url": URL})
            assert queued.status_code == 202
            assert bob.post(
                "/api/auth/login", json={"username": "bob", "password": PASSWORD}
            ).is_success
            app.state.ingestion_manager.prune()
            assert alice.get(f"/api/jobs/{first}").json()["status"] == "running"
            charlie = second_client(app, alice)
            signup(charlie, "charlie")
            assert (
                charlie.post("/api/playlists/ingest", json={"url": URL}).status_code
                == 503
            )
        finally:
            release.set()
        assert wait_job(alice, first)["status"] == "done"
        assert wait_job(bob, queued.json()["job_id"])["status"] == "done"


def test_failed_metadata_releases_unused_video_reservation(
    tmp_path, local_vectors, monkeypatch
):
    def fail(*args):
        raise YouTubeFetchError("fixture provider failure")

    monkeypatch.setattr(ingest, "list_playlist_videos", fail)
    app = app_with_vectors(
        settings(tmp_path, daily_video_ingest_quota=2), local_vectors
    )
    with TestClient(app) as client:
        signup(client)
        for _ in range(2):
            job = add(client, "https://www.youtube.com/playlist?list=PL_SAMPLE")
            assert job["error_code"] == "YOUTUBE_UNAVAILABLE"
        usage = client.get("/api/usage").json()
        assert usage["submitted_videos"]["remaining"] == 2
        assert usage["ingestion_jobs"]["used"] == 2


def test_shutdown_does_not_lose_blocking_job_reservation(
    tmp_path, local_vectors, monkeypatch
):
    config = settings(tmp_path, job_shutdown_timeout_seconds=1)
    app = app_with_vectors(config, local_vectors)
    entered = threading.Event()
    release = threading.Event()

    def block(*args):
        entered.set()
        release.wait(4)
        raise YouTubeFetchError("metadata stopped")

    monkeypatch.setattr(ingest, "list_playlist_videos", block)
    try:
        with TestClient(app) as client:
            signup(client)
            submitted = client.post("/api/playlists/ingest", json={"url": URL})
            assert submitted.status_code == 202
            assert entered.wait(2)
            tenant = app.state.workspace_store.authenticate("alice", PASSWORD).tenant_id
            manager = app.state.ingestion_manager
            threading.Timer(0.7, release.set).start()
        assert manager.quota.usage(tenant)["submitted_videos"]["reserved"] == 0
        assert (
            manager.quota.job(tenant, submitted.json()["job_id"])["state"]
            == "cancelled"
        )
    finally:
        release.set()


def test_migrate_preserves_legacy_rows_and_sessions(tmp_path):
    location = tmp_path / "old.sqlite"
    with sqlite3.connect(location) as conn:
        conn.executescript(MIGRATIONS[0])
        conn.execute("INSERT INTO accounts VALUES ('tenant','alice',X'01',X'02')")
        conn.execute(
            "INSERT INTO sessions VALUES ('digest','tenant',?)", (int(time()) + 3600,)
        )
        conn.execute("INSERT INTO playlists VALUES ('tenant','playlist','Title')")
        video = PlaylistVideo(
            video_id=VIDEO,
            video_title="Video",
            video_url=URL,
            transcript_status="ready",
            chunk_count=1,
        )
        conn.execute(
            "INSERT INTO videos VALUES ('tenant','playlist',?,0,?)",
            (VIDEO, video.model_dump_json()),
        )
    store = WorkspaceStore(location)
    WorkspaceStore(location)
    with store._db() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS)
        assert conn.execute("SELECT active_version FROM videos").fetchone()[0] is None
        assert conn.execute("SELECT digest FROM sessions").fetchone()[0] == "digest"
    assert store.list_videos("tenant", "playlist")[0] == video


@pytest.mark.parametrize(
    "failure", ["embedding", "partial_write", "verify", "activation"]
)
def test_failed_reindex_preserves_previous_active_version(
    tmp_path, offline, local_vectors, monkeypatch, failure
):
    app = app_with_vectors(settings(tmp_path), local_vectors)
    with TestClient(app) as client:
        signup(client)
        assert add(client)["indexed"] == 1
        manager = app.state.ingestion_manager
        tenant = app.state.workspace_store.authenticate("alice", PASSWORD).tenant_id
        with manager.indexes.pin_active(tenant, PLAYLIST, VIDEO) as versions:
            first = versions[VIDEO]

        def fail(*args, **kwargs):
            raise EmbeddingError("failed")

        if failure == "embedding":
            monkeypatch.setattr(manager.embeddings, "embed_documents", fail)
        elif failure == "partial_write":
            original = local_vectors.upsert_chunks
            monkeypatch.setattr(
                ingest,
                "chunk_transcript",
                lambda _: [
                    TextChunk(0, 0, 5, "first replacement", 2),
                    TextChunk(1, 5, 10, "second replacement", 2),
                ],
            )

            def partial(payloads, vectors, **kwargs):
                original(payloads[:1], vectors[:1], **kwargs)
                raise VectorStoreError("failure after remote write")

            monkeypatch.setattr(local_vectors, "upsert_chunks", partial)
        elif failure == "verify":
            monkeypatch.setattr(local_vectors, "verify_generation", fail)
        else:

            def fail_activation(*args, **kwargs):
                with app.state.workspace_store._db(write=True) as conn:
                    conn.execute("UPDATE videos SET active_version='would-be-partial'")
                    raise sqlite3.OperationalError("simulated rollback")

            monkeypatch.setattr(manager.indexes, "activate", fail_activation)
        outcome = add(client, force=True)
        assert outcome["status"] == "failed"
        assert "previous captions" in outcome["videos"][0]["reason"]
        with manager.indexes.pin_active(tenant, PLAYLIST, VIDEO) as versions:
            assert versions == {VIDEO: first}
        answer = client.post(
            "/api/chat", json={"playlist_id": PLAYLIST, "question": "What is this?"}
        ).json()
        assert answer["found"] and answer["sources"][0]["timestamp_label"] == "00:05"


def test_replacement_is_paired_with_video_legacy_and_pinned_until_query_finishes(
    tmp_path, local_vectors, monkeypatch
):
    store = WorkspaceStore(tmp_path / "indexes.sqlite")
    tenant = store.signup("alice", PASSWORD).tenant_id
    other_tenant = store.signup("bob", PASSWORD).tenant_id
    videos = [
        PlaylistVideo(
            video_id=vid,
            video_title=vid,
            video_url=URL,
            chunk_count=1,
            transcript_status="ready",
        )
        for vid in (VIDEO, OTHER)
    ]
    store.save_playlist(tenant, "PL", "Mixed", videos)
    indexes = IndexVersions(store, local_vectors, 1)

    def insert(video, version, text, owner=tenant):
        payload = {
            "playlist_id": "PL",
            "video_id": video,
            "chunk_index": 0,
            "text": text,
        }
        if version is not None:
            payload["index_version"] = version
        local_vectors.upsert_chunks([payload], [[1.0, 0, 0]], tenant_id=owner)

    insert(VIDEO, None, "legacy-a")
    insert(OTHER, None, "legacy-b")
    insert(VIDEO, None, "other tenant", other_tenant)
    insert(VIDEO, "wrong", "wrong generation")
    with indexes.pin_active(tenant, "PL", None) as pinned:
        indexes.stage(tenant, "PL", VIDEO, "new")
        insert(VIDEO, "new", "replacement-a")
        insert(OTHER, "new", "mismatched generation")
        indexes.activate(tenant, "PL", videos[0], "new")
        with store._db(write=True) as conn:
            conn.execute(
                "UPDATE index_generations SET cleanup_after=0 WHERE state='obsolete'"
            )
        indexes.cleanup()
        hits = local_vectors.search(
            [1.0, 0, 0], "PL", tenant_id=tenant, active_versions=pinned
        )
        assert {hit.text for hit in hits} == {"legacy-a", "legacy-b"}
        assert {
            hit.text for hit in indexes.search([1.0, 0, 0], tenant, "PL", None, 10)
        } == {
            "replacement-a",
            "legacy-b",
        }

    delete = local_vectors.delete_generation

    def transient_failure(*args):
        raise VectorStoreError("temporary cleanup failure")

    with monkeypatch.context() as patch:
        patch.setattr(local_vectors, "delete_generation", transient_failure)
        indexes.cleanup()
    with store._db(write=True) as conn:
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM index_generations WHERE state='obsolete'"
            ).fetchone()[0]
            == 1
        )
        conn.execute(
            "UPDATE index_generations SET cleanup_after=0 WHERE state='obsolete'"
        )
    monkeypatch.setattr(local_vectors, "delete_generation", delete)
    indexes.cleanup()
    assert not local_vectors.search(
        [1.0, 0, 0], "PL", VIDEO, tenant_id=tenant, active_versions={VIDEO: None}
    )
    assert (
        local_vectors.search([1.0, 0, 0], "PL", VIDEO, tenant_id=other_tenant)[0].text
        == "other tenant"
    )
    indexes.stage(tenant, "PL", OTHER, "second")
    insert(OTHER, "second", "replacement-b")
    indexes.activate(tenant, "PL", videos[1], "second")
    assert {
        hit.text for hit in indexes.search([1.0, 0, 0], tenant, "PL", None, 10)
    } == {
        "replacement-a",
        "replacement-b",
    }
    assert indexes.delete_playlist(tenant, "PL")
    assert not indexes.search([1.0, 0, 0], tenant, "PL", None, 10)


def test_watch_only_counts_submitted_videos(
    tmp_path, local_vectors, offline, monkeypatch
):
    def unavailable(*args):
        raise TranscriptSkippedError("no captions")

    monkeypatch.setattr(ingest, "fetch_transcript", unavailable)
    app = app_with_vectors(settings(tmp_path), local_vectors)
    with TestClient(app) as client:
        signup(client)
        assert add(client)["status"] == "done"
        usage = client.get("/api/usage").json()
        assert usage["submitted_videos"]["used"] == 1
        assert usage["stored_videos"]["used"] == 1
        assert usage["submitted_videos"]["reserved"] == 0


def test_missing_ai_configuration_degrades_without_provider_calls(
    tmp_path, offline, monkeypatch
):
    def no_captions(*args):
        raise TranscriptSkippedError("no captions")

    monkeypatch.setattr(ingest, "fetch_transcript", no_captions)
    app = create_app(
        settings(
            tmp_path,
            gemini_api_key="",
            groq_api_key="",
            qdrant_url="",
            qdrant_api_key="",
        )
    )
    with TestClient(app) as client:
        assert client.get("/api/health/live").status_code == 200
        readiness = client.get("/api/health/ready")
        assert readiness.status_code == 503
        assert readiness.json()["checks"] == {
            "sqlite": "verified",
            "qdrant": "missing",
            "groq": "missing",
            "gemini": "missing",
        }
        signup(client)
        assert add(client)["status"] == "done"
        assert client.delete(f"/api/playlists/{PLAYLIST}").is_success
        assert app.state.llm is None and app.state.embeddings is None


def test_oversized_chunked_body_is_rejected_without_echo(tmp_path, local_vectors):
    app = app_with_vectors(settings(tmp_path, max_api_body_bytes=1024), local_vectors)
    with TestClient(app) as client:
        oversized = (part for part in [b"sensitive" * 80, b"sensitive" * 80])
        response = client.post(
            "/api/auth/login",
            content=oversized,
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 413
        assert "sensitive" not in response.text


def test_catalog_limits_and_terminal_retention(
    tmp_path, local_vectors, offline, monkeypatch
):
    config = settings(
        tmp_path,
        max_stored_videos_per_tenant=1,
        max_playlists_per_tenant=1,
        job_retention_seconds=1,
    )
    app = app_with_vectors(config, local_vectors)
    with TestClient(app) as client:
        signup(client)
        done = add(client)
        assert done["status"] == "done"
        rejected = add(client, f"https://youtu.be/{OTHER}")
        assert rejected["error_code"] == "QUOTA_EXCEEDED"
        assert client.get("/api/usage").json()["stored_videos"]["used"] == 1
        assert client.get("/api/usage").json()["submitted_videos"]["used"] == 1
        monkeypatch.setattr(ingest, "time", lambda: done["expires_at"] + 1)
        monkeypatch.setattr(quota_manager, "time", lambda: done["expires_at"] + 1)
        manager = app.state.ingestion_manager
        manager.prune()
        manager.quota.cleanup()
        assert client.get(f"/api/jobs/{done['job_id']}").status_code == 404
        assert client.get(f"/api/jobs/{rejected['job_id']}").status_code == 200


def test_successful_reindex_and_abandoned_generation_cleanup(
    tmp_path, local_vectors, offline
):
    app = app_with_vectors(settings(tmp_path), local_vectors)
    with TestClient(app) as client:
        signup(client)
        assert add(client)["indexed"] == 1
        manager = app.state.ingestion_manager
        store = app.state.workspace_store
        tenant = store.authenticate("alice", PASSWORD).tenant_id
        with manager.indexes.pin_active(tenant, PLAYLIST, VIDEO) as old:
            first = old[VIDEO]
            assert add(client, force=True)["indexed"] == 1
            with manager.indexes.pin_active(tenant, PLAYLIST, VIDEO) as new:
                assert new[VIDEO] != first
                local_vectors.verify_generation(tenant, PLAYLIST, VIDEO, new[VIDEO], 1)
            local_vectors.verify_generation(tenant, PLAYLIST, VIDEO, first, 1)

        restarted = IndexVersions(store, local_vectors, 1)
        manager.indexes.stage(tenant, PLAYLIST, VIDEO, "orphan")
        local_vectors.upsert_chunks(
            [
                {
                    "playlist_id": PLAYLIST,
                    "video_id": VIDEO,
                    "chunk_index": 0,
                    "index_version": "orphan",
                }
            ],
            [[1.0, 0.0, 0.0]],
            tenant_id=tenant,
        )
        restarted.recover()
        with store._db(write=True) as conn:
            conn.execute(
                "UPDATE index_generations SET cleanup_after=0 WHERE state='obsolete'"
            )
        restarted.cleanup()
        local_vectors.verify_generation(tenant, PLAYLIST, VIDEO, first, 0)
        local_vectors.verify_generation(tenant, PLAYLIST, VIDEO, "orphan", 0)
        local_vectors.verify_generation(tenant, PLAYLIST, VIDEO, new[VIDEO], 1)


def test_dedicated_job_poll_limit_does_not_consume_general_bucket(
    tmp_path, local_vectors
):
    app = app_with_vectors(
        settings(tmp_path, private_rate_limit=1, job_rate_limit=2), local_vectors
    )
    with TestClient(app) as client:
        signup(client)
        assert client.get("/api/usage").status_code == 200
        assert client.get("/api/usage").status_code == 429
        for _ in range(2):
            assert client.get("/api/jobs/unknown").status_code == 404
        assert client.get("/api/jobs/unknown").status_code == 429


def test_chat_backpressure_rejects_before_consuming_quota(
    tmp_path, local_vectors, offline, monkeypatch
):
    app = app_with_vectors(
        settings(tmp_path, max_concurrent_chat_requests=1, chat_rate_limit=3),
        local_vectors,
    )
    entered = threading.Event()
    release = threading.Event()

    def embed(_):
        entered.set()
        assert release.wait(3)
        return [1.0, 0.0, 0.0]

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        signup(client)
        assert add(client)["indexed"] == 1
        monkeypatch.setattr(app.state.embeddings, "embed_query", embed)
        payload = {"playlist_id": PLAYLIST, "question": "What does PlayTube do?"}
        inflight = executor.submit(client.post, "/api/chat", json=payload)
        try:
            assert entered.wait(2)
            busy = client.post("/api/chat", json=payload)
            assert (
                busy.status_code == 503 and busy.json()["error"]["code"] == "CHAT_BUSY"
            )
            assert client.get("/api/usage").json()["chat_requests"]["used"] == 1
        finally:
            release.set()
        response = inflight.result(timeout=4)
        assert response.status_code == 200
        assert response.headers["X-RateLimit-Remaining"] == "2"
        assert client.post("/api/chat", json=payload).status_code == 200
