from __future__ import annotations

from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models

from app.services.vector_store import (
    QdrantVectorStore,
    VectorStoreError,
    deterministic_point_id,
)


def test_deterministic_point_ids() -> None:
    id_a1 = deterministic_point_id("vid123", 0, playlist_id="p", tenant_id="a")
    id_a2 = deterministic_point_id("vid123", 0, playlist_id="p", tenant_id="a")
    id_b = deterministic_point_id("vid123", 1, playlist_id="p", tenant_id="a")
    id_c = deterministic_point_id("vid999", 0, playlist_id="p", tenant_id="a")

    assert id_a1 == id_a2
    assert id_a1 != id_b
    assert id_a1 != id_c
    assert id_a1 != deterministic_point_id("vid123", 0, playlist_id="p", tenant_id="b")
    assert id_a1 != deterministic_point_id("vid123", 0, playlist_id="q", tenant_id="a")
    assert deterministic_point_id("v", 0, playlist_id="b:c", tenant_id="a") != (
        deterministic_point_id("v", 0, playlist_id="c", tenant_id="a:b")
    )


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
                params=SimpleNamespace(
                    vectors=models.VectorParams(
                        size=self.vector_size, distance=models.Distance.COSINE
                    )
                )
            ),
            payload_schema={
                field: SimpleNamespace(data_type=models.PayloadSchemaType.KEYWORD)
                for field in self.payload_indexes
            },
        )

    def create_payload_index(
        self, collection_name: str, field_name: str, field_schema, wait=False
    ) -> None:
        assert wait is True
        self.payload_indexes.append(field_name)

    def count(self, **kwargs):
        assert kwargs["exact"]
        return SimpleNamespace(count=0)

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
    assert set(fake.payload_indexes) == {
        "tenant_id",
        "playlist_id",
        "video_id",
        "index_version",
    }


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
        {
            "playlist_id": "p",
            "video_id": "v1",
            "chunk_index": 0,
            "text": "hello",
            "tenant_id": "spoofed",
        },
        {"playlist_id": "p", "video_id": "v1", "chunk_index": 1, "text": "world"},
    ]
    vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    count = store.upsert_chunks(records, vectors, tenant_id="a")
    assert count == 2
    points = fake.upserted_batches[0]
    assert points[0].id == deterministic_point_id(
        "v1", 0, playlist_id="p", tenant_id="a"
    )
    assert points[1].id == deterministic_point_id(
        "v1", 1, playlist_id="p", tenant_id="a"
    )
    assert points[0].payload["tenant_id"] == "a"
    assert records[0]["tenant_id"] == "spoofed"


def test_real_qdrant_isolates_tenants_and_playlists() -> None:
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(
        url="", api_key="", collection_name="play_tube", embed_dim=3, client=client
    )
    with pytest.warns(UserWarning, match="Payload indexes have no effect"):
        store.ensure_collection()

    vector = [1.0, 0.0, 0.0]

    def seed(tenant: str, playlist: str, label: str) -> None:
        store.upsert_chunks(
            [
                {
                    "video_id": "same",
                    "playlist_id": playlist,
                    "chunk_index": 0,
                    "video_title": label,
                    "text": label,
                }
            ],
            [vector],
            tenant_id=tenant,
        )

    # All records have identical vectors; only ownership can separate them.
    seed("a", "shared", "Alpha")
    seed("a", "second", "Alpha second playlist")
    seed("b", "shared", "Beta")
    seed("b", "beta-only", "Beta only")
    client.upsert(
        collection_name=store.collection_name,
        points=[
            models.PointStruct(
                id=71,
                vector=vector,
                payload={"playlist_id": "legacy", "video_id": "same", "text": "Legacy"},
            )
        ],
    )

    assert {row.playlist_id for row in store.list_playlists(tenant_id="a")} == {
        "shared",
        "second",
    }
    assert {row.playlist_id for row in store.list_playlists(tenant_id="b")} == {
        "shared",
        "beta-only",
    }
    assert [
        row.video_title for row in store.list_playlist_videos("shared", tenant_id="a")
    ] == ["Alpha"]
    assert store.list_playlist_videos("beta-only", tenant_id="a") == []
    assert [
        row.text for row in store.search(vector, "shared", top_k=10, tenant_id="a")
    ] == ["Alpha"]
    assert [
        row.text for row in store.search(vector, "shared", "same", tenant_id="b")
    ] == ["Beta"]
    assert store.search(vector, "legacy", tenant_id="a") == []
    assert not store.is_video_indexed("legacy", "same", tenant_id="a")
    assert not store.is_video_indexed("second", "same", tenant_id="b")
    assert not store.delete_playlist("beta-only", tenant_id="a")
    assert not store.delete_playlist("legacy", tenant_id="a")

    store.delete_video_chunks("same", playlist_id="shared", tenant_id="a")
    assert not store.is_video_indexed("shared", "same", tenant_id="a")
    assert store.is_video_indexed("second", "same", tenant_id="a")
    assert store.is_video_indexed("shared", "same", tenant_id="b")
    seed("a", "shared", "Alpha replaced")
    assert [row.text for row in store.search(vector, "shared", tenant_id="a")] == [
        "Alpha replaced"
    ]
    assert store.delete_playlist("shared", tenant_id="a")
    assert store.is_video_indexed("shared", "same", tenant_id="b")
    assert client.count(store.collection_name, exact=True).count == 4
    client.close()


def test_data_operations_reject_empty_tenant() -> None:
    store = QdrantVectorStore(
        url="", api_key="", collection_name="play_tube", embed_dim=3, client=object()
    )
    for operation in (
        lambda: store.list_playlists(tenant_id=""),
        lambda: store.list_playlist_videos("p", tenant_id=""),
        lambda: store.search([1, 0, 0], "p", tenant_id=""),
        lambda: store.is_video_indexed("p", "v", tenant_id=""),
        lambda: store.delete_video_chunks("v", playlist_id="p", tenant_id=""),
        lambda: store.delete_playlist("p", tenant_id=""),
        lambda: store.upsert_chunks([], [], tenant_id=""),
    ):
        with pytest.raises(ValueError, match="tenant_id"):
            operation()


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")
def test_search_can_limit_results_to_ready_videos() -> None:
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(
        url="",
        api_key="",
        collection_name="play_tube",
        embed_dim=3,
        client=client,
    )
    store.ensure_collection()
    vector = [1.0, 0.0, 0.0]
    store.upsert_chunks(
        [
            {"video_id": vid, "playlist_id": "playlist", "chunk_index": 0, "text": vid}
            for vid in ("ready", "incomplete")
        ],
        [vector, vector],
        tenant_id="owner",
    )
    assert [
        hit.video_id
        for hit in store.search(
            vector,
            "playlist",
            tenant_id="owner",
            ready_video_ids={"ready"},
        )
    ] == ["ready"]
    assert (
        store.search(vector, "playlist", tenant_id="owner", ready_video_ids=set()) == []
    )
