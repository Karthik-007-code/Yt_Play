from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.vector_store import (
    QdrantVectorStore,
    VectorStoreError,
    deterministic_point_id,
)


def test_deterministic_point_ids() -> None:
    id_a1 = deterministic_point_id("vid123", 0)
    id_a2 = deterministic_point_id("vid123", 0)
    id_b = deterministic_point_id("vid123", 1)
    id_c = deterministic_point_id("vid999", 0)

    assert id_a1 == id_a2
    assert id_a1 != id_b
    assert id_a1 != id_c


class _FakeQdrantClient:
    def __init__(self, exists: bool = False, vector_size: int = 768) -> None:
        self.exists = exists
        self.vector_size = vector_size
        self.created = False
        self.payload_indexes: list[str] = []
        self.upserted_batches: list = []

    def collection_exists(self, collection_name: str) -> bool:
        return self.exists

    def create_collection(self, collection_name: str, vectors_config) -> None:
        self.created = True
        self.exists = True
        self.vector_size = vectors_config.size

    def get_collection(self, collection_name: str):
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(vectors=SimpleNamespace(size=self.vector_size))
            ),
            payload_schema={},
        )

    def create_payload_index(self, collection_name: str, field_name: str, field_schema) -> None:
        self.payload_indexes.append(field_name)

    def upsert(self, collection_name: str, points: list, wait: bool = True) -> None:
        self.upserted_batches.append(points)


def test_ensure_collection_creates_and_indexes() -> None:
    fake = _FakeQdrantClient(exists=False)
    store = QdrantVectorStore(
        url="https://example.qdrant.io",
        api_key="key",
        collection_name="play_tube",
        embed_dim=768,
        client=fake,
    )
    store.ensure_collection()
    assert fake.created is True
    assert set(fake.payload_indexes) == {"playlist_id", "video_id"}


def test_ensure_collection_raises_on_dim_mismatch() -> None:
    fake = _FakeQdrantClient(exists=True, vector_size=3072)
    store = QdrantVectorStore(
        url="https://example.qdrant.io",
        api_key="key",
        collection_name="play_tube",
        embed_dim=768,
        client=fake,
    )
    with pytest.raises(VectorStoreError, match="3072"):
        store.ensure_collection()


def test_upsert_chunks_uses_deterministic_ids() -> None:
    fake = _FakeQdrantClient(exists=True, vector_size=3)
    store = QdrantVectorStore(
        url="https://example.qdrant.io",
        api_key="key",
        collection_name="play_tube",
        embed_dim=3,
        client=fake,
    )
    records = [
        {"video_id": "v1", "chunk_index": 0, "text": "hello"},
        {"video_id": "v1", "chunk_index": 1, "text": "world"},
    ]
    vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    count = store.upsert_chunks(records, vectors)
    assert count == 2
    points = fake.upserted_batches[0]
    assert points[0].id == deterministic_point_id("v1", 0)
    assert points[1].id == deterministic_point_id("v1", 1)
