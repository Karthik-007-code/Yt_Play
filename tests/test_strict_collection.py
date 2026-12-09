"""Strict server contract exercised with a fake because local Qdrant accepts unindexed filters."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from test_reliability import app_with_vectors, settings, signup, wait_job
from test_reliability import offline as offline_fixture

from app.services import ingest
from app.services.vector_store import (
    REQUIRED_INDEXES,
    QdrantVectorStore,
    VectorStoreError,
)
from app.services.youtube import TranscriptResult, TranscriptSegment

offline = offline_fixture


class StrictClient:
    def __init__(self):
        self.schema = dict.fromkeys(
            ("tenant_id", "playlist_id", "video_id"), models.PayloadSchemaType.KEYWORD
        )
        self.created = []
        self.exists = True
        self.size = 3
        self.distance = models.Distance.COSINE
        self.filter_status = None
        self.create_status = None
        self.count_value = 0

    def collection_exists(self, name):
        return self.exists

    def create_collection(self, *, collection_name, vectors_config):
        self.exists = True

    def get_collection(self, name):
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(size=self.size, distance=self.distance)
                )
            ),
            payload_schema={
                key: SimpleNamespace(data_type=value)
                for key, value in self.schema.items()
            },
        )

    def create_payload_index(
        self, *, collection_name, field_name, field_schema, wait=False
    ):
        if self.create_status:
            raise UnexpectedResponse(self.create_status, "rejected", b"sensitive", {})
        self.schema[field_name] = field_schema
        self.created.append((field_name, wait))

    def count(self, *, collection_name, count_filter, exact):
        assert exact
        assert set(self.fields(count_filter)) == {
            "tenant_id",
            "playlist_id",
            "video_id",
            "index_version",
        }
        if self.filter_status:
            raise UnexpectedResponse(self.filter_status, "rejected", b"sensitive", {})
        if "index_version" not in self.schema:
            raise UnexpectedResponse(
                400,
                "Bad Request",
                b"Index required but not found for index_version",
                {},
            )
        return SimpleNamespace(count=self.count_value)

    @classmethod
    def fields(cls, condition):
        if isinstance(condition, models.Filter):
            return [field for child in condition.must for field in cls.fields(child)]
        return (
            [condition.key] if hasattr(condition, "key") else [condition.is_empty.key]
        )


def test_existing_collection_reconciles_before_strict_generation_count():
    client = StrictClient()
    store = QdrantVectorStore("", "", "isolated", 3, client=client)
    store.ensure_collection()
    store.verify_generation("tenant", "playlist", "video", "generation", 0)
    assert client.created == [("index_version", True)]


def test_schema_reconciliation_serializes_and_is_idempotent():
    client = StrictClient()
    client.schema.clear()
    client.exists = False
    store = QdrantVectorStore("", "", "isolated", 3, client=client)
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _: store.ensure_collection(), range(16)))
    assert client.created == [(field, True) for field in REQUIRED_INDEXES]


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("index_type", "QDRANT_PAYLOAD_INDEX_TYPE_MISMATCH"),
        ("size", "QDRANT_VECTOR_CONFIGURATION_MISMATCH"),
        ("distance", "QDRANT_VECTOR_CONFIGURATION_MISMATCH"),
        ("create", "QDRANT_AUTH_FAILED"),
    ],
)
def test_incompatible_schema_never_overwrites_an_index(fault, code):
    client = StrictClient()
    if fault == "index_type":
        client.schema["tenant_id"] = models.PayloadSchemaType.INTEGER
    elif fault == "size":
        client.size = 6
    elif fault == "distance":
        client.distance = models.Distance.DOT
    else:
        client.create_status = 403
    store = QdrantVectorStore("", "", "isolated", 3, client=client)
    with pytest.raises(VectorStoreError) as error:
        store.ensure_collection()
    assert error.value.code == code
    assert not client.created


@pytest.mark.parametrize(
    ("provider_status", "code"),
    [
        (400, "QDRANT_FILTER_REJECTED"),
        (401, "QDRANT_AUTH_FAILED"),
        (503, "QDRANT_UNREACHABLE"),
    ],
)
def test_readiness_checks_filters_and_sanitizes_errors(tmp_path, provider_status, code):
    provider = StrictClient()
    store = QdrantVectorStore("", "", "isolated", 3, client=provider)
    app = app_with_vectors(settings(tmp_path), store)
    with TestClient(app) as client:
        first = client.get("/api/health/ready")
        assert first.status_code == 503
        qdrant = first.json()["dependencies"]["qdrant"]
        assert qdrant["connectivity"] == "verified"
        assert qdrant["missing_indexes"] == ["index_version"]
        assert not provider.created
        store.ensure_collection()
        assert client.get("/api/health/ready").status_code == 200

        provider.filter_status = provider_status
        with pytest.raises(VectorStoreError):
            store.verify_generation("tenant", "playlist", "video", "generation", 1)
        result = client.get("/api/health/ready")
        assert result.status_code == 503
        qdrant = result.json()["dependencies"]["qdrant"]
        assert qdrant["error_code"] == code
        assert qdrant["filter_operations"] == "failed"
        assert "sensitive" not in result.text
        assert client.get("/api/health/live").status_code == 200


def test_generation_count_mismatch_remains_distinct():
    provider = StrictClient()
    store = QdrantVectorStore("", "", "isolated", 3, client=provider)
    store.ensure_collection()
    with pytest.raises(VectorStoreError) as error:
        store.verify_generation("tenant", "playlist", "video", "generation", 1)
    assert (error.value.code, error.value.actual) == ("INDEX_GENERATION_INCOMPLETE", 0)


def test_failed_trailer_import_can_retry_and_answer_after_reconciliation(
    tmp_path, monkeypatch, offline
):
    trailer = "Wb8Tq_HD4E8"
    playlist = f"video:{trailer}"
    url = f"https://www.youtube.com/watch?v={trailer}"
    provider = StrictClient()
    local = QdrantClient(":memory:")
    local.create_collection(
        "isolated",
        vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE),
    )
    provider.upsert = local.upsert
    provider.query_points = local.query_points
    store = QdrantVectorStore("", "", "isolated", 3, client=provider)

    def transcript(video):
        return TranscriptResult(
            video,
            "en",
            False,
            [
                TranscriptSegment(
                    "In this test fixture Doom is a fictional character.", 15, 10
                )
            ],
        )

    monkeypatch.setattr(ingest, "fetch_transcript", transcript)
    app = app_with_vectors(settings(tmp_path), store)
    embedded, questions = [], []
    app.state.embeddings.embed_documents = lambda texts: (
        embedded.append(texts) or [[1.0, 0.0, 0.0]] * len(texts)
    )
    app.state.llm.generate_answer = lambda question, chunks, *_: (
        questions.append((question, [chunk.text for chunk in chunks]))
        or "A fictional character [S1]."
    )
    regular_count = provider.count

    def count(**kwargs):
        regular_count(**kwargs)
        return local.count(**kwargs)

    monkeypatch.setattr(provider, "count", count)
    payload = {"url": url}
    try:
        with TestClient(app) as client:
            signup(client)
            provider.create_status = 503
            first = client.post(
                "/api/playlists/ingest",
                json=payload,
                headers={"Idempotency-Key": "failed"},
            )
            job = wait_job(client, first.json()["job_id"])
            assert job["videos"][0]["stage"] == "qdrant_schema"
            assert job["videos"][0]["retryable"]
            assert not embedded
            assert (
                client.get(f"/api/playlists/{playlist}/videos").json()[0]["chunk_count"]
                == 0
            )
            assert client.get("/api/usage").json()["submitted_videos"]["reserved"] == 0
            provider.create_status = None
            replay = client.post(
                "/api/playlists/ingest",
                json=payload,
                headers={"Idempotency-Key": "failed"},
            )
            assert replay.json() == first.json()
            retry = client.post(
                "/api/playlists/ingest",
                json=payload,
                headers={"Idempotency-Key": "new"},
            )
            assert retry.json()["job_id"] != first.json()["job_id"]
            succeeded = wait_job(client, retry.json()["job_id"])
            assert succeeded["indexed"] == 1
            assert client.get("/api/health/ready").status_code == 200
            assert (
                client.get(f"/api/playlists/{playlist}/videos").json()[0]["chunk_count"]
                == 1
            )
            assert client.get("/api/usage").json()["chat_requests"]["used"] == 0

            query = {"playlist_id": playlist, "question": "What is Doom?"}
            answer = client.post("/api/chat", json=query).json()
            assert questions == [
                (
                    "What is Doom?",
                    ["In this test fixture Doom is a fictional character."],
                )
            ]
            assert answer["sources"][0]["start_seconds"] == 15
            app.state.embeddings.embed_query = lambda _: [0.0, 1.0, 0.0]
            abstain = client.post(
                "/api/chat", json=query | {"question": "What is the weather?"}
            ).json()
            assert abstain["found"] is False
            assert len(questions) == 1
            assert client.get("/api/usage").json()["chat_requests"]["used"] == 2

            catalog = app.state.workspace_store
            with catalog._db() as conn:
                active = conn.execute("SELECT active_version FROM videos").fetchone()[0]
            assert active

            # An index can disappear after a prior successful schema check.
            # Exercise the real post-upload failure path, then reconcile it.
            def drop_index_after_upload(**kwargs):
                local.upsert(**kwargs)
                provider.schema.pop("index_version", None)

            with monkeypatch.context() as patch:
                patch.setattr(provider, "upsert", drop_index_after_upload)
                refresh = client.post(
                    "/api/playlists/ingest", json=payload | {"force": True}
                )
                failed = wait_job(client, refresh.json()["job_id"])
                progress = failed["videos"][0]
                assert progress["error_code"] == "QDRANT_PAYLOAD_INDEX_MISSING"
                assert progress["stage"] == "verification"
                assert progress["previous_captions_available"]
                assert client.get("/api/health/ready").status_code == 503
                with catalog._db() as conn:
                    assert (
                        conn.execute("SELECT active_version FROM videos").fetchone()[0]
                        == active
                    )
                    assert (
                        conn.execute(
                            "SELECT COUNT(*) FROM index_generations WHERE state='obsolete'"
                        ).fetchone()[0]
                        == 1
                    )

            fixed = client.post("/api/playlists/ingest", json=payload | {"force": True})
            assert wait_job(client, fixed.json()["job_id"])["indexed"] == 1
            assert client.get("/api/health/ready").status_code == 200
    finally:
        local.close()


def test_chat_usage_counts_admitted_attempts_only(tmp_path, offline, monkeypatch):
    from app.services.embeddings import EmbeddingError
    from app.services.llm import LLMError

    local = QdrantClient(":memory:")
    # StrictClient covers schema enforcement. Keep QdrantLocal's
    # process-wide keyword warning available to the original vector test.
    monkeypatch.setattr(local, "create_payload_index", lambda **kwargs: None)
    vectors = QdrantVectorStore("", "", "isolated", 3, client=local)
    app = app_with_vectors(settings(tmp_path, chat_rate_limit=4), vectors)
    playlist = "video:Wb8Tq_HD4E8"
    query = {"playlist_id": playlist, "question": "What is Doom?"}

    def embedding_failure(*args):
        raise EmbeddingError("provider failure")

    def answer_failure(*args):
        raise LLMError("provider failure")

    try:
        with TestClient(app) as client:
            assert client.post("/api/chat", json=query).status_code == 401
            signup(client)
            assert client.get("/api/usage").json()["chat_requests"]["used"] == 0
            assert (
                client.post("/api/chat", json=query | {"question": " "}).status_code
                == 422
            )
            assert client.get("/api/usage").json()["chat_requests"]["used"] == 0
            assert client.post("/api/chat", json=query).json()["found"] is False
            submitted = client.post(
                "/api/playlists/ingest", json={"url": "https://youtu.be/Wb8Tq_HD4E8"}
            )
            assert wait_job(client, submitted.json()["job_id"])["indexed"] == 1
            with monkeypatch.context() as patch:
                patch.setattr(app.state.embeddings, "embed_query", embedding_failure)
                assert client.post("/api/chat", json=query).status_code == 503
            with monkeypatch.context() as patch:
                patch.setattr(app.state.llm, "generate_answer", answer_failure)
                assert client.post("/api/chat", json=query).status_code == 503
            assert client.post("/api/chat", json=query).status_code == 429
            assert client.get("/api/usage").json()["chat_requests"]["used"] == 3
    finally:
        vectors.close()
