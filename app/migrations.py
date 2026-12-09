"""Forward-only, transactional SQLite migrations."""

MIGRATIONS = (
    """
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
    """,
    """
    CREATE TABLE rate_events (
        policy TEXT NOT NULL, identity TEXT NOT NULL, expires REAL NOT NULL
    );
    CREATE INDEX rate_lookup ON rate_events(policy, identity, expires);
    CREATE INDEX rate_expiry ON rate_events(expires);
    CREATE TABLE quota_usage (
        tenant_id TEXT NOT NULL REFERENCES accounts(tenant_id),
        resource_type TEXT NOT NULL, period_start INTEGER NOT NULL,
        used_count INTEGER NOT NULL DEFAULT 0 CHECK(used_count >= 0),
        reserved_count INTEGER NOT NULL DEFAULT 0 CHECK(reserved_count >= 0),
        updated_at INTEGER NOT NULL,
        PRIMARY KEY(tenant_id, resource_type, period_start)
    );
    CREATE TABLE ingestion_admissions (
        job_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL REFERENCES accounts(tenant_id),
        playlist_id TEXT NOT NULL, period_start INTEGER NOT NULL,
        reserved INTEGER NOT NULL CHECK(reserved >= 0),
        state TEXT NOT NULL CHECK(state IN ('queued','running','done','failed','cancelled')),
        created_at REAL NOT NULL, started_at REAL, completed_at REAL, expires_at REAL,
        error_code TEXT, error_message TEXT
    );
    CREATE INDEX admissions_tenant ON ingestion_admissions(tenant_id,state);
    CREATE TABLE idempotency (
        tenant_id TEXT NOT NULL, operation TEXT NOT NULL, key TEXT NOT NULL,
        payload_hash TEXT NOT NULL, job_id TEXT NOT NULL
            REFERENCES ingestion_admissions(job_id) ON DELETE CASCADE,
        expires_at REAL NOT NULL, PRIMARY KEY(tenant_id,operation,key)
    );
    CREATE INDEX idempotency_expiry ON idempotency(expires_at);
    """,
    """
    ALTER TABLE videos ADD COLUMN active_version TEXT;
    CREATE TABLE index_generations (
        tenant_id TEXT NOT NULL, playlist_id TEXT NOT NULL, video_id TEXT NOT NULL,
        version TEXT NOT NULL, state TEXT NOT NULL
            CHECK(state IN ('staging','active','obsolete')),
        cleanup_after REAL,
        PRIMARY KEY(tenant_id,playlist_id,video_id,version)
    );
    CREATE INDEX generations_cleanup ON index_generations(state, cleanup_after);
    """,
)


def migrate(conn) -> None:
    conn.execute("BEGIN IMMEDIATE")
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > len(MIGRATIONS):
        raise RuntimeError("Workspace database schema is newer than this application.")
    for number, script in enumerate(MIGRATIONS[version:], version + 1):
        for statement in script.split(";"):
            if statement.strip():
                conn.execute(statement)
        conn.execute(f"PRAGMA user_version={number}")
