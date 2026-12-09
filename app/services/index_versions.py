"""SQLite generation pointers and recoverable Qdrant garbage collection."""

import threading
from collections import Counter
from contextlib import contextmanager
from time import time

from app.schemas import PlaylistVideo
from app.services.vector_store import VectorStoreError

# Legacy points have no index_version payload. This value is only stored in
# the cleanup ledger, never used as a Qdrant payload version.
LEGACY = "legacy"


class IndexVersions:
    def __init__(self, catalog, vectors, grace: int):
        self.catalog = catalog
        self.vectors = vectors
        self.grace = grace
        self._lock = threading.Lock()
        self._pins = Counter()
        self._staging: set[tuple[str, str, str, str]] = set()

    def stage(self, tenant, playlist, video, version):
        scope = (tenant, playlist, video, version)
        with self._lock, self.catalog._db(write=True) as conn:
            conn.execute(
                "INSERT INTO index_generations VALUES (?,?,?,?,'staging',NULL)", scope
            )
            self._staging.add(scope)

    def activate(self, tenant, playlist, video: PlaylistVideo, version):
        scope = (tenant, playlist, video.video_id)
        with self.catalog._db(write=True) as conn:
            old = conn.execute(
                "SELECT active_version,data FROM videos WHERE tenant_id=? AND playlist_id=? AND video_id=?",
                scope,
            ).fetchone()
            if old is None:
                raise RuntimeError("Video was removed before activation.")
            changed = conn.execute(
                """UPDATE index_generations SET state='active'
                WHERE tenant_id=? AND playlist_id=? AND video_id=? AND version=? AND state='staging'""",
                (*scope, version),
            ).rowcount
            if changed != 1:
                raise RuntimeError("Index generation was not staged.")
            conn.execute(
                """UPDATE videos SET active_version=?,data=?
                WHERE tenant_id=? AND playlist_id=? AND video_id=?""",
                (version, video.model_dump_json(), *scope),
            )
            old_version = old["active_version"]
            if (
                old_version
                or PlaylistVideo.model_validate_json(old["data"]).transcript_status
                == "ready"
            ):
                self._obsolete(conn, scope, old_version or LEGACY)

        with self._lock:
            self._staging.discard((*scope, version))

    def _obsolete(self, conn, scope, version):
        conn.execute(
            """INSERT INTO index_generations VALUES (?,?,?,?,'obsolete',?)
            ON CONFLICT(tenant_id,playlist_id,video_id,version) DO UPDATE
            SET state='obsolete', cleanup_after=excluded.cleanup_after""",
            (*scope, version, time() + self.grace),
        )

    def abandon(self, tenant, playlist, video, version):
        try:
            with self.catalog._db(write=True) as conn:
                conn.execute(
                    """UPDATE index_generations SET state='obsolete',cleanup_after=?
                    WHERE tenant_id=? AND playlist_id=? AND video_id=? AND version=? AND state='staging'""",
                    (time() + self.grace, tenant, playlist, video, version),
                )
        finally:
            with self._lock:
                self._staging.discard((tenant, playlist, video, version))

    def recover(self):
        with self.catalog._db(write=True) as conn:
            conn.execute(
                "UPDATE index_generations SET state='obsolete',cleanup_after=? WHERE state='staging'",
                (time() + self.grace,),
            )

    def delete_playlist(self, tenant, playlist):
        with self.catalog._db(write=True) as conn:
            videos = conn.execute(
                """SELECT video_id,active_version,data FROM videos
                WHERE tenant_id=? AND playlist_id=?""",
                (tenant, playlist),
            ).fetchall()
            deleted = conn.execute(
                "DELETE FROM playlists WHERE tenant_id=? AND playlist_id=?",
                (tenant, playlist),
            ).rowcount
            for row in videos:
                video = PlaylistVideo.model_validate_json(row["data"])
                if row["active_version"] or video.transcript_status != "unavailable":
                    self._obsolete(
                        conn,
                        (tenant, playlist, row["video_id"]),
                        row["active_version"] or LEGACY,
                    )
            return bool(deleted)

    @contextmanager
    def pin_active(self, tenant, playlist, video_id):
        with self._lock:
            with self.catalog._db() as conn:
                rows = conn.execute(
                    """SELECT video_id,active_version,data FROM videos
                    WHERE tenant_id=? AND playlist_id=? AND (? IS NULL OR video_id=?)""",
                    (tenant, playlist, video_id or None, video_id or None),
                ).fetchall()
            versions = {}
            for row in rows:
                video = PlaylistVideo.model_validate_json(row["data"])
                if video.transcript_status == "ready" and video.chunk_count:
                    versions[row["video_id"]] = row["active_version"]
            pins = [
                (tenant, playlist, video, version or LEGACY)
                for video, version in versions.items()
            ]
            self._pins.update(pins)
        try:
            yield versions
        finally:
            with self._lock:
                for pin in pins:
                    self._pins[pin] -= 1
                    if not self._pins[pin]:
                        del self._pins[pin]

    def search(self, query_vector, tenant, playlist, video, top_k):
        with self.pin_active(tenant, playlist, video) as versions:
            if not versions:
                return []
            return self.vectors.search(
                query_vector,
                playlist,
                video,
                top_k,
                tenant_id=tenant,
                active_versions=versions,
            )

    def cleanup(self):
        # A failed SQLite update may leave an abandoned row in staging. A
        # live uploader registers before releasing the same lock.
        with self._lock, self.catalog._db(write=True) as conn:
            stages = conn.execute(
                "SELECT tenant_id,playlist_id,video_id,version FROM index_generations WHERE state='staging'"
            ).fetchall()
            for stage in stages:
                scope = tuple(stage)
                if scope not in self._staging:
                    self._obsolete(conn, scope[:3], scope[3])

        with self._lock, self.catalog._db() as conn:
            rows = conn.execute(
                """SELECT g.tenant_id,g.playlist_id,g.video_id,g.version FROM index_generations g
                WHERE g.state='obsolete' AND g.cleanup_after<=? AND NOT EXISTS (
                    SELECT 1 FROM videos v WHERE v.tenant_id=g.tenant_id AND v.playlist_id=g.playlist_id
                      AND v.video_id=g.video_id AND COALESCE(v.active_version,'legacy')=g.version
                      AND (v.active_version IS NOT NULL OR json_extract(v.data,'$.transcript_status')='ready')
                ) ORDER BY g.cleanup_after LIMIT 20""",
                (time(),),
            ).fetchall()
            candidates = [tuple(row) for row in rows if not self._pins[tuple(row)]]
        # Obsolete generation IDs are never reactivated. Newly starting queries
        # can only pin the current version, so no network IO needs the pin lock.
        for tenant, playlist, video, version in candidates:
            try:
                self.vectors.delete_generation(
                    tenant, playlist, video, None if version == LEGACY else version
                )
            except VectorStoreError:
                with self.catalog._db(write=True) as conn:
                    conn.execute(
                        """UPDATE index_generations SET cleanup_after=? WHERE
                        tenant_id=? AND playlist_id=? AND video_id=? AND version=? AND state='obsolete'""",
                        (time() + self.grace, tenant, playlist, video, version),
                    )
                continue
            with self.catalog._db(write=True) as conn:
                conn.execute(
                    """DELETE FROM index_generations WHERE tenant_id=? AND playlist_id=?
                    AND video_id=? AND version=? AND state='obsolete'""",
                    (tenant, playlist, video, version),
                )
