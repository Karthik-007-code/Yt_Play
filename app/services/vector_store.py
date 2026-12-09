from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from threading import Lock
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.local.qdrant_local import QdrantLocal
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.schemas import PlaylistSummary, PlaylistVideo

PLAYTUBE_UUID_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL, "https://playtube.local/transcript-chunks"
)


REQUIRED_INDEXES = ("tenant_id", "playlist_id", "video_id", "index_version")
PROBE_ID = "playtube-schema-probe"
QDRANT_CHECKS = (
    "connectivity",
    "collection",
    "vector_configuration",
    "payload_indexes",
    "filter_operations",
)


class VectorStoreError(RuntimeError):
    """Safe diagnostics for a failed Qdrant operation."""

    def __init__(
        self,
        message,
        *,
        code="QDRANT_SCHEMA_NOT_READY",
        phase=None,
        provider_status=None,
        fields=(),
        actual=None,
    ):
        super().__init__(message)
        self.code = code
        self.phase = phase
        self.provider_status = provider_status
        self.fields = fields
        self.actual = actual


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
    video_id: str,
    chunk_index: int,
    *,
    playlist_id: str,
    tenant_id: str,
    index_version: str | None = None,
) -> str:
    """Give each tenant's playlist its own idempotent copy of a video chunk."""
    _tenant_condition(tenant_id)
    parts = [tenant_id, playlist_id, video_id, chunk_index]
    if index_version is not None:
        parts.append(index_version)
    key = json.dumps(parts, separators=(",", ":"))
    return str(uuid.uuid5(PLAYTUBE_UUID_NAMESPACE, key))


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
        self._schema_lock = Lock()
        self._revision_lock = Lock()
        self._schema_revision = 0
        self._client = (
            client
            if client is not None
            else QdrantClient(
                url=url, api_key=api_key or None, timeout=30, check_compatibility=False
            )
        )

    @property
    def payload_indexes_enforced(self):
        return not isinstance(getattr(self._client, "_client", None), QdrantLocal)

    @property
    def schema_revision(self):
        with self._revision_lock:
            return self._schema_revision

    def _invalidate_schema(self):
        with self._revision_lock:
            self._schema_revision += 1

    def _provider_error(self, exc, *, code, phase=None):
        status = exc.status_code if isinstance(exc, UnexpectedResponse) else None
        fields = ()
        if isinstance(exc, UnexpectedResponse) and status == 400:
            # Inspect the provider response for classification only.
            content = exc.content.lower()
            if (
                b"index required" in content
                or b"index not found" in content
                or b"payload index" in content
            ):
                code = "QDRANT_PAYLOAD_INDEX_MISSING"
                fields = tuple(
                    field for field in REQUIRED_INDEXES if field.encode() in content
                )
            elif phase == "filter_operations":
                code = "QDRANT_FILTER_REJECTED"
        elif status in (401, 403):
            code = "QDRANT_AUTH_FAILED"
        elif isinstance(exc, (ResponseHandlingException, OSError, TimeoutError)) or (
            status is not None and status >= 500
        ):
            code = "QDRANT_UNREACHABLE"
        if phase or code in {
            "QDRANT_UNREACHABLE",
            "QDRANT_AUTH_FAILED",
            "QDRANT_PAYLOAD_INDEX_MISSING",
        }:
            self._invalidate_schema()
        return VectorStoreError(
            "Search service operation failed.",
            code=code,
            phase=phase,
            provider_status=status,
            fields=fields,
        )

    def _validate_collection(self, info) -> None:
        vectors = info.config.params.vectors
        size = getattr(vectors, "size", None)
        if size != self.embed_dim:
            raise VectorStoreError(
                f"Expected an unnamed vector of dimension {self.embed_dim}; got {size}.",
                phase="vector_configuration",
                code="QDRANT_VECTOR_CONFIGURATION_MISMATCH",
            )
        if getattr(vectors, "distance", None) != Distance.COSINE:
            raise VectorStoreError(
                "Qdrant collection must use cosine distance.",
                phase="vector_configuration",
                code="QDRANT_VECTOR_CONFIGURATION_MISMATCH",
            )

    def _missing_indexes(self, info):
        schema = info.payload_schema or {}
        incompatible = tuple(
            field
            for field in REQUIRED_INDEXES
            if field in schema and schema[field].data_type != PayloadSchemaType.KEYWORD
        )
        if incompatible:
            raise VectorStoreError(
                "Payload indexes must be keyword indexes.",
                phase="payload_indexes",
                code="QDRANT_PAYLOAD_INDEX_TYPE_MISMATCH",
                fields=incompatible,
            )
        return tuple(field for field in REQUIRED_INDEXES if field not in schema)

    def _probe_filters(self):
        for version in (PROBE_ID, None):
            self._client.count(
                collection_name=self.collection_name,
                count_filter=self._generation_filter(
                    PROBE_ID, PROBE_ID, PROBE_ID, version
                ),
                exact=True,
            )

    def check_collection(self) -> None:
        """Read-only operational probe. Local Qdrant does not enforce payload indexes."""
        self._inspect_collection(reconcile=False)

    def ensure_collection(self) -> None:
        """Reconcile missing indexes, then verify the operational schema."""
        with self._schema_lock:
            self._inspect_collection(reconcile=True)
            self._invalidate_schema()

    def _inspect_collection(self, *, reconcile):
        phase = "connectivity"
        try:
            exists = self._client.collection_exists(self.collection_name)
            phase = "collection"
            if not exists:
                if not reconcile:
                    raise VectorStoreError(
                        "Search collection is missing.",
                        phase=phase,
                        code="QDRANT_COLLECTION_MISSING",
                    )
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embed_dim, distance=Distance.COSINE
                    ),
                )
            info = self._client.get_collection(self.collection_name)
            phase = "vector_configuration"
            self._validate_collection(info)
            phase = "payload_indexes"
            missing = self._missing_indexes(info)
            if reconcile and missing:
                for field in missing:
                    self._client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field,
                        field_schema=PayloadSchemaType.KEYWORD,
                        wait=True,
                    )
                info = self._client.get_collection(self.collection_name)
                missing = self._missing_indexes(info)
            if missing and self.payload_indexes_enforced:
                raise VectorStoreError(
                    "Required keyword indexes are missing.",
                    phase=phase,
                    code="QDRANT_PAYLOAD_INDEX_MISSING",
                    fields=missing,
                )
            phase = "filter_operations"
            self._probe_filters()
        except VectorStoreError:
            self._invalidate_schema()
            raise
        except Exception as exc:
            raise self._provider_error(
                exc, code="QDRANT_SCHEMA_NOT_READY", phase=phase
            ) from exc

    def close(self) -> None:
        self._client.close()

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

    @staticmethod
    def _video_generation(video_id, version):
        video = FieldCondition(key="video_id", match=MatchValue(value=video_id))
        generation = (
            IsEmptyCondition(is_empty=PayloadField(key="index_version"))
            if version is None
            else FieldCondition(key="index_version", match=MatchValue(value=version))
        )
        return Filter(must=[video, generation])

    def _generation_filter(self, tenant, playlist, video, version):
        return Filter(
            must=[
                _tenant_condition(tenant),
                FieldCondition(key="playlist_id", match=MatchValue(value=playlist)),
                self._video_generation(video, version),
            ]
        )

    def delete_generation(self, tenant, playlist, video, version):
        try:
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=self._generation_filter(tenant, playlist, video, version)
                ),
                wait=True,
            )
        except Exception as exc:
            raise self._provider_error(
                exc, code="QDRANT_DELETE_FAILED", phase="filter_operations"
            ) from exc

    def verify_generation(self, tenant, playlist, video, version, chunks):
        try:
            result = self._client.count(
                collection_name=self.collection_name,
                count_filter=self._generation_filter(tenant, playlist, video, version),
                exact=True,
            )
        except Exception as exc:
            raise self._provider_error(
                exc, code="INDEX_VERIFICATION_FAILED", phase="filter_operations"
            ) from exc
        actual = int(result.count)
        if actual != chunks:
            raise VectorStoreError(
                "Replacement index is incomplete.",
                code="INDEX_GENERATION_INCOMPLETE",
                actual=actual,
            )
        return actual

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
            if len(vector) != self.embed_dim or not all(
                math.isfinite(value) for value in vector
            ):
                raise VectorStoreError("Invalid embedding vector.")
            point_id = deterministic_point_id(
                video_id=str(payload["video_id"]),
                chunk_index=int(payload["chunk_index"]),
                playlist_id=str(payload["playlist_id"]),
                tenant_id=tenant_id,
                index_version=payload.get("index_version"),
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
            raise self._provider_error(exc, code="QDRANT_UPSERT_FAILED") from exc

    def search(
        self,
        query_vector: list[float],
        playlist_id: str,
        video_id: str | None = None,
        top_k: int = 6,
        *,
        tenant_id: str,
        ready_video_ids: set[str] | None = None,
        active_versions: dict[str, str | None] | None = None,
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
        if active_versions is not None:
            if not active_versions:
                return []
            must_conditions.append(
                Filter(
                    should=[
                        self._video_generation(video, version)
                        for video, version in sorted(active_versions.items())
                    ]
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
            raise self._provider_error(
                exc, code="QDRANT_SEARCH_FAILED", phase="filter_operations"
            ) from exc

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
