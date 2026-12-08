from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import PlaylistVideo
from app.services.ingest import IngestionManager
from app.services.vector_store import RetrievedChunk
from app.services.youtube import (
    PlaylistMetadata,
    TranscriptResult,
    TranscriptSegment,
    TranscriptSkippedError,
    VideoMetadata,
)
from app.workspaces import WorkspaceStore


def _test_settings(tmp_path: Path) -> Settings:
    return Settings(
        groq_api_key="test-groq",
        groq_model="llama-3.3-70b-versatile",
        gemini_api_key="test-gemini",
        gemini_embed_model="gemini-embedding-001",
        embed_dim=3,
        qdrant_url="https://example.qdrant.io",
        qdrant_api_key="test-qdrant",
        qdrant_collection="play_tube",
        relevance_threshold=0.5,
        workspace_db_path=str(tmp_path / "workspaces.sqlite3"),
    )


def test_settings_missing_keys_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "QDRANT_URL",
        "QDRANT_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    s = Settings(_env_file=None)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        s.validate_required_keys()


def test_settings_accepts_google_api_key_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "goog-123")
    monkeypatch.setenv("GROQ_API_KEY", "groq-123")
    monkeypatch.setenv("QDRANT_URL", "https://qdrant.example.com")
    monkeypatch.setenv("QDRANT_API_KEY", "qd-123")

    s = Settings(_env_file=None)
    s.validate_required_keys()
    assert s.gemini_api_key == "goog-123"


def test_health_chat_playlist_and_stream_endpoints(tmp_path: Path) -> None:
    app = create_app(
        settings_override=_test_settings(tmp_path), verify_collection_on_startup=False
    )

    class _FakeEmbeddings:
        def embed_query(self, q: str) -> list[float]:
            return [1.0, 0.0, 0.0]

    class _FakeVectorStore:
        def __init__(self) -> None:
            self.scores_to_return: list[RetrievedChunk] = []
            self.deleted_calls: list[str] = []

        def ensure_collection(self) -> None:
            return None

        def search(
            self,
            query_vector,
            playlist_id,
            video_id=None,
            top_k=6,
            *,
            tenant_id,
            ready_video_ids=None,
        ):
            assert tenant_id == tenant and ready_video_ids == {"v1"}
            return self.scores_to_return

        def delete_playlist(self, playlist_id: str, *, tenant_id: str) -> bool:
            assert tenant_id == tenant
            self.deleted_calls.append(playlist_id)
            return playlist_id == "PL1"

    class _FakeLLM:
        def __init__(self) -> None:
            self.called = False

        def rewrite_question(self, q, history):
            return q

        def generate_answer(self, question, chunks, history=None):
            self.called = True
            return "Embeddings are 768-d vectors [S1]."

        def stream_answer(self, question, chunks, history=None):
            yield "Embeddings "
            yield "are vectors [S1]."

    fake_vs = _FakeVectorStore()
    fake_llm = _FakeLLM()
    app.state.embeddings = _FakeEmbeddings()
    app.state.vector_store = fake_vs
    app.state.llm = fake_llm

    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["keys_configured"]["groq_api_key"] is True

        assert client.get("/api/playlists").status_code == 401
        assert (
            client.post(
                "/api/auth/signup",
                json={
                    "username": "alice",
                    "password": "example correct horse",
                },
            ).status_code
            == 200
        )
        catalog = app.state.workspace_store
        tenant = catalog.authenticate("alice", "example correct horse").tenant_id
        catalog.save_playlist(
            tenant,
            "PL1",
            "Playlist 1",
            [
                PlaylistVideo(
                    video_id="v1",
                    video_title="Embeddings 101",
                    chunk_count=3,
                    transcript_status="ready",
                    video_url="https://www.youtube.com/watch?v=v1",
                ),
            ],
        )

        # Low relevance score -> no LLM call, honest not-found
        fake_vs.scores_to_return = [
            RetrievedChunk(
                video_id="v1",
                video_title="Video 1",
                channel=None,
                playlist_id="PL1",
                playlist_title="Playlist 1",
                chunk_index=0,
                start_seconds=10.0,
                end_seconds=50.0,
                text="Unrelated text",
                language="en",
                video_url="https://www.youtube.com/watch?v=v1",
                thumbnail=None,
                score=0.2,
            )
        ]
        chat_miss = client.post(
            "/api/chat",
            json={"playlist_id": "PL1", "question": "What is quantum gravity?"},
        )
        assert chat_miss.status_code == 200
        assert chat_miss.json()["found"] is False
        assert chat_miss.json()["sources"] == []
        assert fake_llm.called is False

        # High relevance score -> calls LLM and returns citation
        fake_vs.scores_to_return = [
            RetrievedChunk(
                video_id="v1",
                video_title="Embeddings 101",
                channel="AI",
                playlist_id="PL1",
                playlist_title="Playlist 1",
                chunk_index=0,
                start_seconds=75.0,
                end_seconds=120.0,
                text="Embeddings are 768-d vectors.",
                language="en",
                video_url="https://www.youtube.com/watch?v=v1",
                thumbnail=None,
                score=0.92,
            )
        ]
        chat_hit = client.post(
            "/api/chat",
            json={"playlist_id": "PL1", "question": "What are embeddings?"},
        )
        assert chat_hit.status_code == 200
        hit_body = chat_hit.json()
        assert hit_body["found"] is True
        assert fake_llm.called is True
        assert hit_body["sources"][0]["timestamp_label"] == "01:15"
        assert hit_body["sources"][0]["cited"] is True

        # SSE streaming mode
        stream_res = client.post(
            "/api/chat",
            json={
                "playlist_id": "PL1",
                "question": "What are embeddings?",
                "stream": True,
            },
        )
        assert stream_res.status_code == 200
        assert "event: done" in stream_res.text
        done_line = [
            line for line in stream_res.text.splitlines() if line.startswith("data: ")
        ][-1]
        done_json = json.loads(done_line.removeprefix("data: "))
        assert done_json["answer"] == "Embeddings are vectors [S1]."
        assert done_json["sources"][0]["cited"] is True

        # Playlist listing, video listing, and deletion
        assert len(client.get("/api/playlists").json()) == 1
        assert client.get("/api/playlists/PL1/videos").json()[0]["video_id"] == "v1"
        assert client.delete("/api/playlists/PL1").status_code == 200
        assert client.delete("/api/playlists/MISSING").status_code == 404

        # Invalid YouTube URL rejected
        bad_ingest = client.post(
            "/api/playlists/ingest",
            json={"url": "https://example.com/not-youtube"},
        )
        assert bad_ingest.status_code == 400


def test_ingestion_manager_skips_missing_transcript_without_failing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import app.services.ingest as ingest_mod

    monkeypatch.setattr(
        ingest_mod,
        "list_playlist_videos",
        lambda parsed, max_videos: PlaylistMetadata(
            playlist_id="PL_TEST",
            title="Test PL",
            videos=[
                VideoMetadata(
                    video_id="ok_vid",
                    title="Working Video",
                    channel="Ch",
                    duration=45.0,
                    thumbnail=None,
                    video_url="https://www.youtube.com/watch?v=ok_vid",
                ),
                VideoMetadata(
                    video_id="no_tx",
                    title="No Caption Video",
                    channel="Ch",
                    duration=30.0,
                    thumbnail=None,
                    video_url="https://www.youtube.com/watch?v=no_tx",
                ),
            ],
        ),
    )

    def _fake_fetch(video_id: str) -> TranscriptResult:
        if video_id == "no_tx":
            raise TranscriptSkippedError("Transcripts are disabled for this video")
        return TranscriptResult(
            video_id=video_id,
            language_code="hi",
            is_generated=False,
            segments=[
                TranscriptSegment(
                    text="यह एक परीक्षण वीडियो है जिसमें वेक्टर खोज समझाई गई है।",
                    start=0.0,
                    duration=45.0,
                )
            ],
        )

    monkeypatch.setattr(ingest_mod, "fetch_transcript", _fake_fetch)

    fake_embeddings = SimpleNamespace(
        embed_documents=lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
    )
    upserted: list[list[dict]] = []
    fake_store = SimpleNamespace(
        ensure_collection=lambda: None,
        upsert_chunks=lambda payloads, vectors, *, tenant_id: (
            upserted.append(payloads) or len(payloads)
        ),
    )

    catalog = WorkspaceStore(tmp_path / "test.sqlite3")
    alice = catalog.signup("alice", "example password")
    bob = catalog.signup("bob", "example password 2")

    async def _run() -> None:
        manager = IngestionManager(
            embeddings=fake_embeddings,  # type: ignore[arg-type]
            vector_store=fake_store,  # type: ignore[arg-type]
            concurrency=2,
            catalog=catalog,
        )
        resp = manager.start_ingest(
            "https://www.youtube.com/playlist?list=PL_TEST", tenant_id=alice.tenant_id
        )
        for _ in range(50):
            job = manager.get_job(resp.job_id, tenant_id=alice.tenant_id)
            if job and job.status in ("done", "failed"):
                break
            await asyncio.sleep(0.02)
        assert job is not None
        assert job.status == "done"
        assert job.total_videos == 2
        assert job.processed == 2
        assert job.indexed == 1
        assert len(job.skipped) == 1
        assert job.skipped[0].video_id == "no_tx"
        assert "captions" in job.skipped[0].reason.lower()
        assert manager.get_job(resp.job_id, tenant_id=bob.tenant_id) is None
        videos = catalog.list_videos(alice.tenant_id, "PL_TEST")
        assert len(videos) == 2 and videos[1].transcript_status == "unavailable"
        assert videos[1].video_url.endswith("no_tx")
        assert catalog.list_videos(bob.tenant_id, "PL_TEST") == []
        assert len(upserted) == 1
        assert upserted[0][0]["language"] == "hi"

    asyncio.run(_run())


def test_two_workspaces_watch_only_persistence_and_session_revocation(
    tmp_path, monkeypatch
):
    from app.services import ingest
    from app.services.youtube import YouTubeFetchError

    def unavailable_metadata(*args):
        raise YouTubeFetchError("metadata unavailable")

    def no_captions(*args):
        raise TranscriptSkippedError("captions disabled")

    def no_services(*args, **kwargs):
        pytest.fail("Watch-only must not call vector storage, embeddings, or LLM")

    monkeypatch.setattr(ingest, "list_playlist_videos", unavailable_metadata)
    monkeypatch.setattr(ingest, "fetch_transcript", no_captions)
    settings = _test_settings(tmp_path)
    app = create_app(settings_override=settings, verify_collection_on_startup=False)
    app.state.vector_store = SimpleNamespace(
        ensure_collection=no_services, search=no_services, delete_playlist=no_services
    )
    app.state.embeddings = SimpleNamespace(embed_query=no_services)
    app.state.llm = SimpleNamespace()
    video_id = "dQw4w9WgXcQ"
    playlist_id = f"video:{video_id}"
    payload = {"url": f"https://youtu.be/{video_id}"}
    alice_credentials = {"username": "alice", "password": "long example password"}
    bob_credentials = {"username": "bob", "password": "different example password"}

    import time

    with TestClient(app) as alice:
        assert alice.get("/").status_code == 200
        assert alice.get("/workspace").status_code == 200
        assert (
            alice.post(
                "/api/auth/signup",
                json=alice_credentials,
                headers={"Origin": "https://another.example"},
            ).status_code
            == 403
        )
        auth = alice.post("/api/auth/signup", json=alice_credentials)
        assert (
            auth.status_code == 200 and "httponly" in auth.headers["set-cookie"].lower()
        )
        assert "samesite=strict" in auth.headers["set-cookie"].lower()
        assert (
            alice.post(
                "/api/auth/signup", json={**alice_credentials, "username": "ALICE"}
            ).status_code
            == 409
        )
        submitted = alice.post("/api/playlists/ingest", json=payload)
        assert submitted.status_code == 202
        job = submitted.json()["job_id"]
        for _ in range(100):
            result = alice.get(f"/api/jobs/{job}")
            if result.json()["status"] == "done":
                break
            time.sleep(0.01)
        assert result.json()["status"] == "done"
        videos = alice.get(f"/api/playlists/{playlist_id}/videos").json()
        assert videos[0]["transcript_status"] == "unavailable"
        assert videos[0]["video_url"] == f"https://www.youtube.com/watch?v={video_id}"
        assert alice.get("/api/playlists").json()[0]["chunk_count"] == 0
        assert (
            alice.post(
                "/api/chat",
                json={"playlist_id": playlist_id, "question": "What is said?"},
            ).json()["found"]
            is False
        )

        bob = TestClient(app)
        assert bob.post("/api/auth/signup", json=bob_credentials).status_code == 200
        assert bob.get(f"/api/jobs/{job}").status_code == 404
        assert bob.get("/api/playlists").json() == []
        assert bob.get(f"/api/playlists/{playlist_id}/videos").json() == []
        assert bob.delete(f"/api/playlists/{playlist_id}").status_code == 404
        old_session = alice.cookies.get("playtube_session")
        assert alice.post("/api/auth/logout").status_code == 200
        assert (
            alice.get(
                "/api/auth/me",
                headers={
                    "Cookie": f"playtube_session={old_session}",
                },
            ).status_code
            == 401
        )

    restarted_app = create_app(
        settings_override=settings, verify_collection_on_startup=False
    )
    restarted_app.state.vector_store = app.state.vector_store
    restarted_app.state.embeddings = app.state.embeddings
    restarted_app.state.llm = app.state.llm
    with TestClient(restarted_app) as restarted:
        assert (
            restarted.post("/api/auth/login", json=alice_credentials).status_code == 200
        )
        assert restarted.get("/api/playlists").json()[0]["playlist_id"] == playlist_id
        assert restarted.delete(f"/api/playlists/{playlist_id}").status_code == 200
        assert restarted.get("/api/playlists").json() == []
