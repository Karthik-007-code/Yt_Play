from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import PlaylistSummary, PlaylistVideo
from app.services.ingest import IngestionManager
from app.services.vector_store import RetrievedChunk
from app.services.youtube import (
    PlaylistMetadata,
    TranscriptResult,
    TranscriptSegment,
    TranscriptSkippedError,
    VideoMetadata,
)


def _test_settings() -> Settings:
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


def test_health_chat_playlist_and_stream_endpoints() -> None:
    app = create_app(settings_override=_test_settings(), verify_collection_on_startup=False)

    class _FakeEmbeddings:
        def embed_query(self, q: str) -> list[float]:
            return [1.0, 0.0, 0.0]

    class _FakeVectorStore:
        def __init__(self) -> None:
            self.scores_to_return: list[RetrievedChunk] = []
            self.deleted_calls: list[str] = []

        def ensure_collection(self) -> None:
            return None

        def search(self, query_vector, playlist_id, video_id=None, top_k=6):
            return self.scores_to_return

        def list_playlists(self):
            return [
                PlaylistSummary(
                    playlist_id="PL1",
                    playlist_title="Playlist 1",
                    video_count=1,
                    chunk_count=3,
                )
            ]

        def list_playlist_videos(self, playlist_id: str):
            return [
                PlaylistVideo(
                    video_id="v1",
                    video_title="Embeddings 101",
                    channel="AI",
                    duration=120.0,
                    language="en",
                    chunk_count=3,
                    video_url="https://www.youtube.com/watch?v=v1",
                )
            ]

        def delete_playlist(self, playlist_id: str) -> bool:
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
            json={"playlist_id": "PL1", "question": "What are embeddings?", "stream": True},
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
        is_video_indexed=lambda pid, vid: False,
        delete_video_chunks=lambda vid: None,
        upsert_chunks=lambda payloads, vectors: upserted.append(payloads) or len(payloads),
    )

    async def _run() -> None:
        manager = IngestionManager(
            embeddings=fake_embeddings,  # type: ignore[arg-type]
            vector_store=fake_store,  # type: ignore[arg-type]
            concurrency=2,
        )
        resp = manager.start_ingest("https://www.youtube.com/playlist?list=PL_TEST")
        for _ in range(50):
            job = manager.get_job(resp.job_id)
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
        assert "disabled" in job.skipped[0].reason.lower()
        assert len(upserted) == 1
        assert upserted[0][0]["language"] == "hi"

    asyncio.run(_run())
