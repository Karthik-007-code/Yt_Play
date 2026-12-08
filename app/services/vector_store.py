from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.schemas import PlaylistSummary, PlaylistVideo

logger = logging.getLogger(__name__)

PLAYTUBE_UUID_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL, "https://playtube.local/transcript-chunks"
)


class VectorStoreError(RuntimeError):
    """Raised when Qdrant operations fail or collection schema mismatches."""


@dataclass(frozen=True)
class RetrievedChunk:
    video_id: str
    video_title: str
    channel: str | None
    playlist_id: str
    playlist_title: str
    chunk_index: int
    start_seconds: float
    end_seconds: float
    text: str
    language: str | None
    video_url: str
    thumbnail: str | None
    score: float


def _tenant_condition(tenant_id: str) -> FieldCondition:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id must be a nonempty string.")
    return FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id))


def deterministic_point_id(
    video_id: str, chunk_index: int, *, playlist_id: str, tenant_id: str
) -> str:
    """Give each tenant's playlist its own idempotent copy of a video chunk."""
    _tenant_condition(tenant_id)
    key = json.dumps(
        [tenant_id, playlist_id, video_id, chunk_index], separators=(",", ":")
    )
    return str(uuid.uuid5(PLAYTUBE_UUID_NAMESPACE, key))


def _extract_vector_size(collection_info: Any) -> int | None:
    vectors = getattr(
        getattr(getattr(collection_info, "config", None), "params", None),
        "vectors",
        None,
    )
    if vectors is None:
        return None
    if hasattr(vectors, "size"):
        return int(vectors.size)
    if isinstance(vectors, dict) and vectors:
        first = next(iter(vectors.values()))
        if hasattr(first, "size"):
            return int(first.size)
    return None


class QdrantVectorStore:
    """Manages the Qdrant Cloud collection, idempotent upserts, and filtered search."""

    def __init__(
        self,
        url: str,
        api_key: str,
        collection_name: str,
        embed_dim: int,
        client: Any | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.embed_dim = embed_dim
        self._client = (
            client
            if client is not None
            else QdrantClient(url=url, api_key=api_key, timeout=30)
        )

    def ensure_collection(self) -> None:
        """Create the Qdrant collection and keyword indexes if missing, or verify vector size."""
        try:
            exists = self._client.collection_exists(self.collection_name)
            if not exists:
                logger.info(
                    "Creating Qdrant collection '%s' (dim=%d, distance=Cosine)",
                    self.collection_name,
                    self.embed_dim,
                )
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embed_dim,
                        distance=Distance.COSINE,
                    ),
                )
                self._ensure_payload_indexes(existing_schema={})
                return

            info = self._client.get_collection(self.collection_name)
            existing_size = _extract_vector_size(info)
            if existing_size is not None and existing_size != self.embed_dim:
                raise VectorStoreError(
                    f"Qdrant collection '{self.collection_name}' exists with vector size "
                    f"{existing_size}, which does not match EMBED_DIM={self.embed_dim}. "
                    f"Update EMBED_DIM or recreate the collection."
                )

            existing_schema = getattr(info, "payload_schema", None) or {}
            self._ensure_payload_indexes(existing_schema=existing_schema)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to verify or create Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    def _ensure_payload_indexes(self, existing_schema: dict[str, Any]) -> None:
        for field_name in ("tenant_id", "playlist_id", "video_id"):
            if field_name not in existing_schema:
                self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )

    def is_video_indexed(
        self, playlist_id: str, video_id: str, *, tenant_id: str
    ) -> bool:
        """Check for existing chunks within a tenant and playlist."""
        tenant = _tenant_condition(tenant_id)
        try:
            flt = Filter(
                must=[
                    tenant,
                    FieldCondition(
                        key="playlist_id", match=MatchValue(value=playlist_id)
                    ),
                    FieldCondition(key="video_id", match=MatchValue(value=video_id)),
                ]
            )
            result = self._client.count(
                collection_name=self.collection_name,
                count_filter=flt,
                exact=True,
            )
            return int(result.count) > 0
        except Exception as exc:
            raise VectorStoreError(f"Failed checking indexed status: {exc}") from exc

    def delete_video_chunks(
        self, video_id: str, *, playlist_id: str, tenant_id: str
    ) -> None:
        """Remove chunks only for the specified workspace, playlist, and video."""
        tenant = _tenant_condition(tenant_id)
        try:
            flt = Filter(
                must=[
                    tenant,
                    FieldCondition(
                        key="playlist_id", match=MatchValue(value=playlist_id)
                    ),
                    FieldCondition(key="video_id", match=MatchValue(value=video_id)),
                ]
            )
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(filter=flt),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed deleting chunks for video {video_id}: {exc}"
            ) from exc

    def upsert_chunks(
        self,
        records: list[dict[str, Any]],
        vectors: list[list[float]],
        batch_size: int = 100,
        *,
        tenant_id: str,
    ) -> int:
        """Upsert chunk payloads and vectors with deterministic UUID5 point IDs."""
        _tenant_condition(tenant_id)
        if len(records) != len(vectors):
            raise ValueError("records and vectors must have the same length.")
        if not records:
            return 0

        points: list[PointStruct] = []
        for payload, vector in zip(records, vectors, strict=True):
            point_id = deterministic_point_id(
                video_id=str(payload["video_id"]),
                chunk_index=int(payload["chunk_index"]),
                playlist_id=str(payload["playlist_id"]),
                tenant_id=tenant_id,
            )
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={**payload, "tenant_id": tenant_id},
                )
            )

        try:
            for i in range(0, len(points), batch_size):
                self._client.upsert(
                    collection_name=self.collection_name,
                    points=points[i : i + batch_size],
                    wait=True,
                )
            return len(points)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed upserting chunks into Qdrant: {exc}"
            ) from exc

    def search(
        self,
        query_vector: list[float],
        playlist_id: str,
        video_id: str | None = None,
        top_k: int = 6,
        *,
        tenant_id: str,
        ready_video_ids: set[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run filtered cosine similarity search in Qdrant."""
        must_conditions = [
            _tenant_condition(tenant_id),
            FieldCondition(key="playlist_id", match=MatchValue(value=playlist_id)),
        ]
        if video_id:
            must_conditions.append(
                FieldCondition(key="video_id", match=MatchValue(value=video_id))
            )
        if ready_video_ids is not None:
            if not ready_video_ids:
                return []
            must_conditions.append(
                FieldCondition(
                    key="video_id", match=MatchAny(any=sorted(ready_video_ids))
                )
            )
        flt = Filter(must=must_conditions)

        try:
            if hasattr(self._client, "query_points"):
                response = self._client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    query_filter=flt,
                    limit=top_k,
                    with_payload=True,
                )
                hits = response.points
            else:
                hits = self._client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    query_filter=flt,
                    limit=top_k,
                    with_payload=True,
                )
        except Exception as exc:
            raise VectorStoreError(f"Qdrant search failed: {exc}") from exc

        results: list[RetrievedChunk] = []
        for hit in hits:
            payload = getattr(hit, "payload", None) or {}
            vid = str(payload.get("video_id", ""))
            results.append(
                RetrievedChunk(
                    video_id=vid,
                    video_title=str(payload.get("video_title", vid)),
                    channel=payload.get("channel"),
                    playlist_id=str(payload.get("playlist_id", playlist_id)),
                    playlist_title=str(payload.get("playlist_title", playlist_id)),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    start_seconds=float(payload.get("start_seconds", 0.0)),
                    end_seconds=float(payload.get("end_seconds", 0.0)),
                    text=str(payload.get("text", "")),
                    language=payload.get("language"),
                    video_url=str(
                        payload.get("video_url")
                        or f"https://www.youtube.com/watch?v={vid}"
                    ),
                    thumbnail=payload.get("thumbnail"),
                    score=float(getattr(hit, "score", 0.0) or 0.0),
                )
            )
        return results

    def _scroll_all(
        self,
        scroll_filter: Filter,
        with_payload: list[str],
        page_size: int = 500,
    ) -> list[dict[str, Any]]:
        payloads: list[dict[str, Any]] = []
        offset: Any = None
        try:
            while True:
                records, next_offset = self._client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=scroll_filter,
                    limit=page_size,
                    offset=offset,
                    with_payload=with_payload,
                    with_vectors=False,
                )
                for rec in records:
                    if rec.payload:
                        payloads.append(rec.payload)
                if next_offset is None or not records:
                    break
                offset = next_offset
        except Exception as exc:
            raise VectorStoreError(f"Failed scrolling Qdrant records: {exc}") from exc
        return payloads

    def list_playlists(self, *, tenant_id: str) -> list[PlaylistSummary]:
        """List all indexed playlists with video and chunk counts."""
        rows = self._scroll_all(
            scroll_filter=Filter(must=[_tenant_condition(tenant_id)]),
            with_payload=["playlist_id", "playlist_title", "video_id", "thumbnail"],
        )
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            pid = row.get("playlist_id")
            if not pid:
                continue
            entry = grouped.setdefault(
                str(pid),
                {
                    "playlist_title": str(row.get("playlist_title") or pid),
                    "videos": set(),
                    "chunk_count": 0,
                    "thumbnail": row.get("thumbnail"),
                },
            )
            entry["chunk_count"] += 1
            if row.get("video_id"):
                entry["videos"].add(str(row["video_id"]))
            if not entry["thumbnail"] and row.get("thumbnail"):
                entry["thumbnail"] = row.get("thumbnail")

        summaries = [
            PlaylistSummary(
                playlist_id=pid,
                playlist_title=data["playlist_title"],
                video_count=len(data["videos"]),
                chunk_count=data["chunk_count"],
                thumbnail=data["thumbnail"],
            )
            for pid, data in grouped.items()
        ]
        summaries.sort(key=lambda s: s.playlist_title.lower())
        return summaries

    def list_playlist_videos(
        self, playlist_id: str, *, tenant_id: str
    ) -> list[PlaylistVideo]:
        """List all indexed videos belonging to a playlist."""
        flt = Filter(
            must=[
                _tenant_condition(tenant_id),
                FieldCondition(key="playlist_id", match=MatchValue(value=playlist_id)),
            ]
        )
        rows = self._scroll_all(
            scroll_filter=flt,
            with_payload=[
                "video_id",
                "video_title",
                "channel",
                "duration",
                "language",
                "video_url",
                "thumbnail",
            ],
        )
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            vid = row.get("video_id")
            if not vid:
                continue
            vid_str = str(vid)
            entry = grouped.setdefault(
                vid_str,
                {
                    "video_title": str(row.get("video_title") or vid_str),
                    "channel": row.get("channel"),
                    "duration": row.get("duration"),
                    "language": row.get("language"),
                    "chunk_count": 0,
                    "video_url": str(
                        row.get("video_url")
                        or f"https://www.youtube.com/watch?v={vid_str}"
                    ),
                    "thumbnail": row.get("thumbnail"),
                },
            )
            entry["chunk_count"] += 1

        return [
            PlaylistVideo(
                video_id=vid,
                video_title=data["video_title"],
                channel=data["channel"],
                duration=float(data["duration"])
                if data["duration"] is not None
                else None,
                language=data["language"],
                chunk_count=data["chunk_count"],
                video_url=data["video_url"],
                thumbnail=data["thumbnail"],
            )
            for vid, data in grouped.items()
        ]

    def delete_playlist(self, playlist_id: str, *, tenant_id: str) -> bool:
        """Delete all vectors belonging to playlist_id. Returns True if any existed."""
        flt = Filter(
            must=[
                _tenant_condition(tenant_id),
                FieldCondition(key="playlist_id", match=MatchValue(value=playlist_id)),
            ]
        )
        try:
            count_resp = self._client.count(
                collection_name=self.collection_name,
                count_filter=flt,
                exact=True,
            )
            if int(count_resp.count) == 0:
                return False
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(filter=flt),
                wait=True,
            )
            return True
        except Exception as exc:
            raise VectorStoreError(
                f"Failed deleting playlist '{playlist_id}' from Qdrant: {exc}"
            ) from exc
