"""SQLite database management with WAL mode, foreign keys, and schema migrations."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS principals (
    principal_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    auth_mode TEXT NOT NULL,
    is_admin INTEGER NOT NULL DEFAULT 0,
    max_documents INTEGER NOT NULL,
    max_chunks INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_principals_tenant ON principals(tenant_id);

CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    logical_source_key TEXT NOT NULL,
    source_type TEXT NOT NULL,
    original_filename TEXT,
    canonical_url TEXT,
    title TEXT,
    current_version_id TEXT,
    version_number INTEGER NOT NULL DEFAULT 1,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    extraction_status TEXT NOT NULL,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    is_deleted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(tenant_id, logical_source_key)
);
CREATE INDEX IF NOT EXISTS idx_documents_tenant_active
    ON documents(tenant_id, is_deleted, updated_at);

CREATE TABLE IF NOT EXISTS document_versions (
    version_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    version_number INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    parser_name TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    extraction_status TEXT NOT NULL,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    etag TEXT,
    last_modified TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(document_id) REFERENCES documents(document_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_doc_versions_dedup
    ON document_versions(tenant_id, content_hash, parser_version);
CREATE INDEX IF NOT EXISTS idx_doc_versions_doc
    ON document_versions(document_id, version_number);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    document_version_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    embedding BLOB NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_version TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    provenance_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(document_id) REFERENCES documents(document_id) ON DELETE CASCADE,
    FOREIGN KEY(document_version_id) REFERENCES document_versions(version_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc
    ON chunks(tenant_id, document_id, document_version_id);
CREATE INDEX IF NOT EXISTS idx_chunks_tenant_version
    ON chunks(tenant_id, embedding_model, embedding_version, embedding_dim);

CREATE TABLE IF NOT EXISTS tenant_index_state (
    tenant_id TEXT PRIMARY KEY,
    index_version INTEGER NOT NULL DEFAULT 0,
    embedding_model TEXT,
    embedding_version TEXT,
    embedding_dim INTEGER,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    title TEXT,
    turn_count INTEGER NOT NULL DEFAULT 0,
    total_chars INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_tenant_expires
    ON sessions(tenant_id, expires_at);

CREATE TABLE IF NOT EXISTS turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    original_query TEXT NOT NULL,
    rewritten_query TEXT NOT NULL,
    rewrite_reason TEXT,
    answer TEXT NOT NULL,
    status TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    citations_json TEXT NOT NULL DEFAULT '[]',
    provider TEXT,
    model TEXT,
    finish_reason TEXT,
    verification_status TEXT NOT NULL,
    token_usage_json TEXT NOT NULL DEFAULT '{}',
    latencies_ms_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_turns_session
    ON turns(tenant_id, session_id, turn_index);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    job_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    idempotency_key TEXT,
    source_type TEXT NOT NULL,
    source_descriptor TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0.0,
    document_id TEXT,
    document_version_id TEXT,
    deduplicated INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_tenant_idempotency
    ON ingestion_jobs(tenant_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_jobs_tenant_status
    ON ingestion_jobs(tenant_id, status, created_at);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    run_id TEXT PRIMARY KEY,
    git_commit TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    split TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    prompt_version TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    result_paths_json TEXT NOT NULL DEFAULT '[]',
    summary_metrics_json TEXT NOT NULL DEFAULT '{}'
);
"""

MIGRATIONS: list[tuple[int, str]] = [
    (1, SCHEMA_V1),
]


class Database:
    """Thread-safe SQLite database wrapper configured for WAL mode and foreign keys."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._local = threading.local()
        self._all_connections: list[sqlite3.Connection] = []
        self._is_memory = str(self.path) == ":memory:"
        self._shared_memory_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self._shared_memory_conn = self._open_connection()
        self.migrate()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _get_connection(self) -> sqlite3.Connection:
        if self._is_memory:
            assert self._shared_memory_conn is not None
            return self._shared_memory_conn
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_connection()
            self._local.conn = conn
            with self._lock:
                self._all_connections.append(conn)
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._get_connection()
        with self._lock:
            yield conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._get_connection()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK;")
                raise
            else:
                conn.execute("COMMIT;")

    def migrate(self) -> None:
        with self.connection() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);"
            )
            applied = {
                int(row["version"])
                for row in conn.execute("SELECT version FROM schema_migrations;").fetchall()
            }
            for version, sql in MIGRATIONS:
                if version in applied:
                    continue
                conn.executescript(sql)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) "
                    "VALUES (?, datetime('now'));",
                    (version,),
                )

    def ping(self) -> bool:
        with self.connection() as conn:
            row = conn.execute("SELECT 1 AS ok;").fetchone()
            return bool(row and row["ok"] == 1)

    def close(self) -> None:
        with self._lock:
            if self._shared_memory_conn is not None:
                self._shared_memory_conn.close()
                self._shared_memory_conn = None
            for conn in self._all_connections:
                with suppress(sqlite3.Error):
                    conn.close()
            self._all_connections.clear()
            if hasattr(self._local, "conn"):
                del self._local.conn
