"""SQLite-backed accounts, opaque sessions, and a catalog independent of captions."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from app.schemas import PlaylistSummary, PlaylistVideo


@dataclass(frozen=True)
class Workspace:
    tenant_id: str
    username: str


def _password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024**2
    )


def _session_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class WorkspaceStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    tenant_id TEXT PRIMARY KEY, username TEXT COLLATE NOCASE UNIQUE NOT NULL,
                    salt BLOB NOT NULL, password_digest BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    digest TEXT PRIMARY KEY, tenant_id TEXT NOT NULL REFERENCES accounts(tenant_id),
                    expires_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expires_at);
                CREATE TABLE IF NOT EXISTS playlists (
                    tenant_id TEXT NOT NULL REFERENCES accounts(tenant_id), playlist_id TEXT NOT NULL,
                    title TEXT NOT NULL, PRIMARY KEY (tenant_id, playlist_id)
                );
                CREATE TABLE IF NOT EXISTS videos (
                    tenant_id TEXT NOT NULL, playlist_id TEXT NOT NULL, video_id TEXT NOT NULL,
                    position INTEGER NOT NULL, data TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, playlist_id, video_id),
                    FOREIGN KEY (tenant_id, playlist_id) REFERENCES playlists(tenant_id, playlist_id)
                        ON DELETE CASCADE
                );
            """)

    @contextmanager
    def _db(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                yield conn
        finally:
            conn.close()

    def signup(self, username: str, password: str) -> Workspace | None:
        account = Workspace(str(uuid.uuid4()), username)
        salt = secrets.token_bytes(16)
        digest = _password_digest(password, salt)
        with self._db() as conn:
            row = conn.execute(
                "INSERT INTO accounts VALUES (?, ?, ?, ?) ON CONFLICT(username) DO NOTHING",
                (account.tenant_id, account.username, salt, digest),
            )
            return account if row.rowcount == 1 else None

    def authenticate(self, username: str, password: str) -> Workspace | None:
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM accounts WHERE username=?", (username,)
            ).fetchone()
        digest = _password_digest(password, row["salt"] if row else bytes(16))
        if row is None or not hmac.compare_digest(digest, row["password_digest"]):
            return None
        return Workspace(row["tenant_id"], row["username"])

    def create_session(self, account: Workspace, ttl: int) -> str:
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        with self._db() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at<=?", (now,))
            conn.execute(
                "INSERT INTO sessions VALUES (?, ?, ?)",
                (
                    _session_digest(token),
                    account.tenant_id,
                    now + ttl,
                ),
            )
        return token

    def resolve_session(self, token: str | None) -> Workspace | None:
        if not token or len(token) != 43:
            return None
        with self._db() as conn:
            row = conn.execute(
                """
                SELECT a.tenant_id, a.username FROM sessions s JOIN accounts a USING (tenant_id)
                WHERE s.digest=? AND s.expires_at>?
            """,
                (_session_digest(token), int(time.time())),
            ).fetchone()
        return Workspace(row["tenant_id"], row["username"]) if row else None

    def revoke_session(self, token: str | None) -> None:
        if token and len(token) == 43:
            with self._db() as conn:
                conn.execute(
                    "DELETE FROM sessions WHERE digest=?", (_session_digest(token),)
                )

    def save_playlist(
        self, tenant_id: str, playlist_id: str, title: str, videos: list[PlaylistVideo]
    ) -> None:
        with self._db() as conn:
            conn.execute(
                """
                INSERT INTO playlists VALUES (?, ?, ?) ON CONFLICT(tenant_id, playlist_id)
                DO UPDATE SET title=excluded.title
            """,
                (tenant_id, playlist_id, title),
            )
            conn.executemany(
                """
                INSERT INTO videos VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, playlist_id, video_id) DO UPDATE SET position=excluded.position
            """,
                [
                    (
                        tenant_id,
                        playlist_id,
                        video.video_id,
                        position,
                        video.model_dump_json(),
                    )
                    for position, video in enumerate(videos)
                ],
            )

    def save_video(
        self, tenant_id: str, playlist_id: str, video: PlaylistVideo
    ) -> None:
        with self._db() as conn:
            conn.execute(
                """
                UPDATE videos SET data=? WHERE tenant_id=? AND playlist_id=? AND video_id=?
            """,
                (video.model_dump_json(), tenant_id, playlist_id, video.video_id),
            )

    def list_playlists(self, tenant_id: str) -> list[PlaylistSummary]:
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT p.playlist_id, p.title, v.data FROM playlists p LEFT JOIN videos v
                USING (tenant_id, playlist_id) WHERE p.tenant_id=?
                ORDER BY p.title COLLATE NOCASE, p.playlist_id, v.position, v.video_id
            """,
                (tenant_id,),
            ).fetchall()
        playlists: dict[str, PlaylistSummary] = {}
        for row in rows:
            pid = row["playlist_id"]
            if pid not in playlists:
                playlists[pid] = PlaylistSummary(
                    playlist_id=pid,
                    playlist_title=row["title"],
                    video_count=0,
                    chunk_count=0,
                )
            if row["data"]:
                video = PlaylistVideo.model_validate_json(row["data"])
                summary = playlists[pid]
                summary.video_count += 1
                summary.chunk_count += video.chunk_count
                if not summary.thumbnail:
                    summary.thumbnail = video.thumbnail
        return list(playlists.values())

    def list_videos(self, tenant_id: str, playlist_id: str) -> list[PlaylistVideo]:
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT data FROM videos WHERE tenant_id=? AND playlist_id=?
                ORDER BY position, video_id
            """,
                (tenant_id, playlist_id),
            ).fetchall()
        return [PlaylistVideo.model_validate_json(row["data"]) for row in rows]

    def delete_playlist(self, tenant_id: str, playlist_id: str) -> bool:
        with self._db() as conn:
            return (
                conn.execute(
                    "DELETE FROM playlists WHERE tenant_id=? AND playlist_id=?",
                    (tenant_id, playlist_id),
                ).rowcount
                == 1
            )
