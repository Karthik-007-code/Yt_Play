"""Durable request accounting and ingestion admission in one SQLite transaction."""

import hashlib
import json
from datetime import UTC, datetime
from time import time

from app.config import Settings
from app.schemas import PlaylistVideo
from app.services.service_error import ServiceError
from app.workspaces import WorkspaceStore

DAY = 86400


def _reset(period: int) -> str:
    return datetime.fromtimestamp(period + DAY, UTC).isoformat()


class QuotaManager:
    def __init__(self, store: WorkspaceStore, settings: Settings):
        self.store = store
        self.settings = settings
        self.daily = {
            "chat_requests": settings.daily_chat_quota,
            "ingestion_jobs": settings.daily_ingest_job_quota,
            "submitted_videos": settings.daily_video_ingest_quota,
        }

    @staticmethod
    def _counts(conn, tenant, resource, period):
        row = conn.execute(
            """SELECT used_count,reserved_count FROM quota_usage
            WHERE tenant_id=? AND resource_type=? AND period_start=?""",
            (tenant, resource, period),
        ).fetchone()
        return tuple(row) if row else (0, 0)

    def _change(self, conn, tenant, resource, period, *, used=0, reserved=0):
        current_used, current_reserved = self._counts(conn, tenant, resource, period)
        conn.execute(
            """INSERT INTO quota_usage VALUES (?,?,?,?,?,?)
            ON CONFLICT(tenant_id,resource_type,period_start) DO UPDATE SET
            used_count=excluded.used_count,reserved_count=excluded.reserved_count,
            updated_at=excluded.updated_at""",
            (
                tenant,
                resource,
                period,
                current_used + used,
                current_reserved + reserved,
                int(time()),
            ),
        )

    @staticmethod
    def _entry(limit, used, reserved=0, period=None):
        return {
            "limit": limit,
            "used": used,
            "reserved": reserved,
            "remaining": max(0, limit - used - reserved),
            "resets_at": _reset(period) if period is not None else None,
        }

    def _check(self, resource, limit, used, reserved, amount, period=None):
        if amount > 0 and used + reserved + amount > limit:
            labels = {
                "chat_requests": "Your daily question limit has been reached.",
                "ingestion_jobs": "Your daily limit for adding links has been reached.",
                "submitted_videos": "This link needs more videos than your remaining daily allowance.",
                "stored_videos": "Your library is full. Remove a playlist to make room.",
                "stored_playlists": "Your playlist library is full. Remove a playlist to make room.",
                "active_jobs": "Wait for one of your current imports to finish.",
            }
            raise ServiceError(
                429,
                "QUOTA_EXCEEDED",
                labels[resource],
                resource=resource,
                **self._entry(limit, used, reserved, period),
            )

    def consume_chat(self, tenant):
        with self.store._db(write=True) as conn:
            period = int(time()) // DAY * DAY
            used, reserved = self._counts(conn, tenant, "chat_requests", period)
            self._check(
                "chat_requests", self.daily["chat_requests"], used, reserved, 1, period
            )
            self._change(conn, tenant, "chat_requests", period, used=1)

    def admit(
        self,
        tenant,
        playlist,
        job,
        url,
        force,
        requested_limit,
        limit,
        key,
        playlist_busy=False,
    ):
        payload_hash = hashlib.sha256(
            json.dumps([url, force, requested_limit], separators=(",", ":")).encode()
        ).hexdigest()
        with self.store._db(write=True) as conn:
            now = time()
            period = int(now) // DAY * DAY
            if key:
                original = conn.execute(
                    """SELECT i.payload_hash,i.expires_at AS key_expiry,a.* FROM idempotency i
                    JOIN ingestion_admissions a USING(job_id)
                    WHERE i.tenant_id=? AND i.operation='ingest' AND i.key=?""",
                    (tenant, key),
                ).fetchone()
                if original:
                    if original["key_expiry"] > now or original["state"] in (
                        "queued",
                        "running",
                    ):
                        if original["payload_hash"] != payload_hash:
                            raise ServiceError(
                                409,
                                "IDEMPOTENCY_CONFLICT",
                                "This retry key belongs to a different import.",
                            )
                        return original["job_id"], original["playlist_id"]
                    conn.execute(
                        "DELETE FROM idempotency WHERE tenant_id=? AND operation='ingest' AND key=?",
                        (tenant, key),
                    )
            if playlist_busy:
                raise ServiceError(
                    409, "PLAYLIST_BUSY", "This playlist is already being updated."
                )
            active = conn.execute(
                """SELECT COUNT(*) FROM ingestion_admissions WHERE tenant_id=?
                AND state IN ('queued','running')""",
                (tenant,),
            ).fetchone()[0]
            self._check(
                "active_jobs", self.settings.max_active_jobs_per_tenant, active, 0, 1
            )
            if conn.execute(
                """SELECT 1 FROM ingestion_admissions WHERE tenant_id=? AND playlist_id=?
                AND state IN ('queued','running')""",
                (tenant, playlist),
            ).fetchone():
                raise ServiceError(
                    409, "PLAYLIST_BUSY", "This playlist is already being updated."
                )
            queued = conn.execute(
                "SELECT COUNT(*) FROM ingestion_admissions WHERE state='queued'"
            ).fetchone()[0]
            if queued >= self.settings.max_global_queued_jobs:
                raise ServiceError(
                    503,
                    "QUEUE_FULL",
                    "Imports are busy. Try again shortly.",
                    headers={"Retry-After": "5"},
                )
            for resource in ("ingestion_jobs", "submitted_videos"):
                used, reserved = self._counts(conn, tenant, resource, period)
                self._check(resource, self.daily[resource], used, reserved, 1, period)
            reservation = min(limit, self.daily["submitted_videos"] - used - reserved)
            self._change(conn, tenant, "ingestion_jobs", period, used=1)
            self._change(conn, tenant, "submitted_videos", period, reserved=reservation)
            conn.execute(
                """INSERT INTO ingestion_admissions
                (job_id,tenant_id,playlist_id,period_start,reserved,state,created_at)
                VALUES (?,?,?,?,?,'queued',?)""",
                (job, tenant, playlist, period, reservation, now),
            )
            if key:
                conn.execute(
                    "INSERT INTO idempotency VALUES (?,'ingest',?,?,?,?)",
                    (
                        tenant,
                        key,
                        payload_hash,
                        job,
                        now + self.settings.idempotency_ttl_seconds,
                    ),
                )
        return None

    def start(self, job):
        with self.store._db(write=True) as conn:
            conn.execute(
                "UPDATE ingestion_admissions SET state='running',started_at=? WHERE job_id=? AND state='queued'",
                (time(), job),
            )

    def save_catalog(self, job, title: str, videos: list[PlaylistVideo]):
        """Reconcile the provisional claim and commit storage and submitted usage together."""
        with self.store._db(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_admissions WHERE job_id=? AND state='running'",
                (job,),
            ).fetchone()
            if row is None:
                raise RuntimeError("Ingestion admission is no longer active.")
            tenant, playlist, period, reservation = (
                row["tenant_id"],
                row["playlist_id"],
                row["period_start"],
                row["reserved"],
            )
            used, reserved = self._counts(conn, tenant, "submitted_videos", period)
            self._check(
                "submitted_videos",
                self.daily["submitted_videos"],
                used,
                reserved - reservation,
                len(videos),
                period,
            )
            existing = {
                r[0]
                for r in conn.execute(
                    "SELECT video_id FROM videos WHERE tenant_id=? AND playlist_id=?",
                    (tenant, playlist),
                )
            }
            has_playlist = conn.execute(
                "SELECT 1 FROM playlists WHERE tenant_id=? AND playlist_id=?",
                (tenant, playlist),
            ).fetchone()
            for resource, table, limit, increment in (
                (
                    "stored_playlists",
                    "playlists",
                    self.settings.max_playlists_per_tenant,
                    int(not has_playlist),
                ),
                (
                    "stored_videos",
                    "videos",
                    self.settings.max_stored_videos_per_tenant,
                    len({video.video_id for video in videos} - existing),
                ),
            ):
                count = conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE tenant_id=?", (tenant,)
                ).fetchone()[0]
                self._check(resource, limit, count, 0, increment)
            self.store._save_playlist(conn, tenant, playlist, title, videos)
            self._change(
                conn,
                tenant,
                "submitted_videos",
                period,
                used=len(videos),
                reserved=-reservation,
            )
            conn.execute(
                "UPDATE ingestion_admissions SET reserved=0 WHERE job_id=?", (job,)
            )

    def finish(self, job, state, code=None, message=None):
        with self.store._db(write=True) as conn:
            self._finish(conn, job, state, code, message)

    def _finish(self, conn, job, state, code, message):
        row = conn.execute(
            "SELECT * FROM ingestion_admissions WHERE job_id=? AND state IN ('queued','running')",
            (job,),
        ).fetchone()
        if row is None:
            return
        if row["reserved"]:
            self._change(
                conn,
                row["tenant_id"],
                "submitted_videos",
                row["period_start"],
                reserved=-row["reserved"],
            )
        now = time()
        retention = (
            self.settings.job_retention_seconds
            if state == "done"
            else self.settings.failed_job_retention_seconds
        )
        conn.execute(
            """UPDATE ingestion_admissions SET state=?,error_code=?,error_message=?,reserved=0,
            completed_at=?,expires_at=? WHERE job_id=?""",
            (state, code, message, now, now + retention, job),
        )

    def recover(self):
        with self.store._db(write=True) as conn:
            for row in conn.execute(
                "SELECT job_id FROM ingestion_admissions WHERE state IN ('queued','running')"
            ).fetchall():
                self._finish(
                    conn,
                    row[0],
                    "failed",
                    "JOB_INTERRUPTED",
                    "This import was interrupted. Submit the link again to restart it.",
                )

    def cleanup(self):
        with self.store._db(write=True) as conn:
            now = time()
            conn.execute("DELETE FROM rate_events WHERE expires<=?", (now,))
            conn.execute("DELETE FROM sessions WHERE expires_at<=?", (now,))
            conn.execute(
                """DELETE FROM idempotency WHERE expires_at<=? AND job_id IN
                         (SELECT job_id FROM ingestion_admissions WHERE completed_at IS NOT NULL)""",
                (now,),
            )
            conn.execute(
                """DELETE FROM ingestion_admissions
                         WHERE completed_at IS NOT NULL AND job_id NOT IN (SELECT job_id FROM idempotency)
                         AND (expires_at<=? OR job_id IN (
                            SELECT job_id FROM ingestion_admissions WHERE completed_at IS NOT NULL
                            ORDER BY completed_at DESC, job_id LIMIT -1 OFFSET ?
                         ))""",
                (now, self.settings.max_retained_jobs),
            )
            conn.execute(
                "DELETE FROM quota_usage WHERE period_start<? AND reserved_count=0",
                (int(now) // DAY * DAY,),
            )

    def job(self, tenant, job):
        with self.store._db() as conn:
            return conn.execute(
                """SELECT * FROM ingestion_admissions WHERE tenant_id=? AND job_id=?
                AND (expires_at IS NULL OR expires_at>? OR job_id IN
                    (SELECT job_id FROM idempotency WHERE expires_at>?))""",
                (tenant, job, time(), time()),
            ).fetchone()

    def usage(self, tenant):
        with self.store._db() as conn:
            conn.execute("BEGIN")
            period = int(time()) // DAY * DAY
            result = {
                resource: self._entry(
                    limit, *self._counts(conn, tenant, resource, period), period
                )
                for resource, limit in self.daily.items()
            }
            for resource, table, clause, limit in (
                (
                    "stored_videos",
                    "videos",
                    "",
                    self.settings.max_stored_videos_per_tenant,
                ),
                (
                    "stored_playlists",
                    "playlists",
                    "",
                    self.settings.max_playlists_per_tenant,
                ),
                (
                    "active_jobs",
                    "ingestion_admissions",
                    "AND state IN ('queued','running')",
                    self.settings.max_active_jobs_per_tenant,
                ),
            ):
                used = conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE tenant_id=? {clause}",
                    (tenant,),
                ).fetchone()[0]
                result[resource] = self._entry(limit, used)
            result["videos_per_job"] = self._entry(self.settings.max_playlist_videos, 0)
            return result
