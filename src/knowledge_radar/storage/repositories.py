"""Tenant-scoped SQLite repositories for documents, chunks, sessions, jobs, and eval runs."""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from knowledge_radar.domain.enums import (
    ExtractionStatus,
    JobStatus,
    ProviderId,
    QueryStatus,
    SourceType,
    VerificationStatus,
)
from knowledge_radar.domain.models import (
    ChunkRecord,
    Citation,
    DocumentRecord,
    DocumentVersionRecord,
    EvaluationRunRecord,
    ExtractionWarning,
    IngestionJobRecord,
    Principal,
    Provenance,
    SessionRecord,
    StageLatenciesMs,
    TokenUsage,
    TurnRecord,
)
from knowledge_radar.errors import AuthorizationError, EmbeddingIndexMismatchError
from knowledge_radar.storage.database import Database


def _dt_to_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _iso_to_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class VectorChunkStore(ABC):
    """Repository interface allowing future Qdrant or pgvector backends."""

    @abstractmethod
    def load_tenant_vectors(
        self,
        tenant_id: str,
        *,
        document_ids: list[str] | None = None,
    ) -> tuple[int, list[ChunkRecord], np.ndarray]:
        """Return (index_version, chunks, float32 matrix of shape (n, dim))."""

    @abstractmethod
    def get_index_version(self, tenant_id: str) -> int:
        """Return monotonic tenant index version for cache invalidation."""


class PrincipalRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert(self, principal: Principal) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO principals(
                    principal_id, tenant_id, display_name, auth_mode,
                    is_admin, max_documents, max_chunks, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(principal_id) DO UPDATE SET
                    tenant_id=excluded.tenant_id,
                    display_name=excluded.display_name,
                    auth_mode=excluded.auth_mode,
                    is_admin=excluded.is_admin,
                    max_documents=excluded.max_documents,
                    max_chunks=excluded.max_chunks
                """,
                (
                    principal.principal_id,
                    principal.tenant_id,
                    principal.display_name,
                    principal.auth_mode.value,
                    int(principal.is_admin),
                    principal.max_documents,
                    principal.max_chunks,
                    _now_iso(),
                ),
            )


class DocumentRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        warnings_raw = json.loads(row["warnings_json"] or "[]")
        return DocumentRecord(
            document_id=row["document_id"],
            tenant_id=row["tenant_id"],
            logical_source_key=row["logical_source_key"],
            source_type=SourceType(row["source_type"]),
            original_filename=row["original_filename"],
            canonical_url=row["canonical_url"],
            title=row["title"],
            current_version_id=row["current_version_id"],
            version_number=int(row["version_number"]),
            chunk_count=int(row["chunk_count"]),
            extraction_status=ExtractionStatus(row["extraction_status"]),
            warnings=[ExtractionWarning.model_validate(w) for w in warnings_raw],
            metadata=json.loads(row["metadata_json"] or "{}"),
            is_deleted=bool(row["is_deleted"]),
            created_at=_iso_to_dt(row["created_at"]) or datetime.now(UTC),
            updated_at=_iso_to_dt(row["updated_at"]) or datetime.now(UTC),
        )

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> DocumentVersionRecord:
        warnings_raw = json.loads(row["warnings_json"] or "[]")
        return DocumentVersionRecord(
            version_id=row["version_id"],
            document_id=row["document_id"],
            tenant_id=row["tenant_id"],
            version_number=int(row["version_number"]),
            content_hash=row["content_hash"],
            parser_name=row["parser_name"],
            parser_version=row["parser_version"],
            extraction_status=ExtractionStatus(row["extraction_status"]),
            warnings=[ExtractionWarning.model_validate(w) for w in warnings_raw],
            metadata=json.loads(row["metadata_json"] or "{}"),
            etag=row["etag"],
            last_modified=row["last_modified"],
            created_at=_iso_to_dt(row["created_at"]) or datetime.now(UTC),
        )

    def find_active_by_content_hash(
        self, tenant_id: str, content_hash: str, parser_version: str
    ) -> tuple[DocumentRecord, DocumentVersionRecord] | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT d.*, v.version_id AS v_id, v.version_number AS v_num,
                       v.content_hash AS v_hash, v.parser_name AS v_parser_name,
                       v.parser_version AS v_parser_version,
                       v.extraction_status AS v_status, v.warnings_json AS v_warnings,
                       v.metadata_json AS v_metadata, v.etag AS v_etag,
                       v.last_modified AS v_last_modified, v.created_at AS v_created_at
                FROM document_versions v
                JOIN documents d ON d.current_version_id = v.version_id
                WHERE v.tenant_id = ?
                  AND v.content_hash = ?
                  AND v.parser_version = ?
                  AND d.tenant_id = ?
                  AND d.is_deleted = 0
                LIMIT 1
                """,
                (tenant_id, content_hash, parser_version, tenant_id),
            ).fetchone()
        if row is None:
            return None
        document = self._row_to_document(row)
        version = DocumentVersionRecord(
            version_id=row["v_id"],
            document_id=row["document_id"],
            tenant_id=row["tenant_id"],
            version_number=int(row["v_num"]),
            content_hash=row["v_hash"],
            parser_name=row["v_parser_name"],
            parser_version=row["v_parser_version"],
            extraction_status=ExtractionStatus(row["v_status"]),
            warnings=[ExtractionWarning.model_validate(w) for w in json.loads(row["v_warnings"])],
            metadata=json.loads(row["v_metadata"]),
            etag=row["v_etag"],
            last_modified=row["v_last_modified"],
            created_at=_iso_to_dt(row["v_created_at"]) or datetime.now(UTC),
        )
        return document, version

    def get_by_logical_source(
        self, tenant_id: str, logical_source_key: str
    ) -> DocumentRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE tenant_id = ? AND logical_source_key = ?;",
                (tenant_id, logical_source_key),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document(self, tenant_id: str, document_id: str) -> DocumentRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE tenant_id = ? AND document_id = ? AND is_deleted = 0;
                """,
                (tenant_id, document_id),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self, tenant_id: str) -> list[DocumentRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE tenant_id = ? AND is_deleted = 0
                ORDER BY updated_at DESC;
                """,
                (tenant_id,),
            ).fetchall()
        return [self._row_to_document(row) for row in rows]

    def count_active_documents(self, tenant_id: str) -> int:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM documents WHERE tenant_id = ? AND is_deleted = 0;",
                (tenant_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def list_versions(self, tenant_id: str, document_id: str) -> list[DocumentVersionRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM document_versions
                WHERE tenant_id = ? AND document_id = ?
                ORDER BY version_number DESC;
                """,
                (tenant_id, document_id),
            ).fetchall()
        return [self._row_to_version(row) for row in rows]

    def soft_delete_document(self, tenant_id: str, document_id: str) -> bool:
        now = _now_iso()
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET is_deleted = 1, chunk_count = 0, updated_at = ?
                WHERE tenant_id = ? AND document_id = ? AND is_deleted = 0;
                """,
                (now, tenant_id, document_id),
            )
            if cursor.rowcount == 0:
                return False
            conn.execute(
                "DELETE FROM chunks WHERE tenant_id = ? AND document_id = ?;",
                (tenant_id, document_id),
            )
            self._bump_index_version(conn, tenant_id, None, None, None, now)
            return True

    def save_document_version_and_chunks(
        self,
        *,
        document: DocumentRecord,
        version: DocumentVersionRecord,
        chunks: list[ChunkRecord],
        embeddings: np.ndarray,
    ) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunks length must match embeddings row count.")
        now = _now_iso()
        with self.db.transaction() as conn:
            if chunks:
                emb_model = chunks[0].embedding_model
                emb_version = chunks[0].embedding_version
                emb_dim = chunks[0].embedding_dim
                self._assert_index_compatibility(
                    conn, document.tenant_id, emb_model, emb_version, emb_dim
                )
            else:
                emb_model = None
                emb_version = None
                emb_dim = None

            conn.execute(
                """
                INSERT INTO documents(
                    document_id, tenant_id, logical_source_key, source_type,
                    original_filename, canonical_url, title, current_version_id,
                    version_number, chunk_count, extraction_status, warnings_json,
                    metadata_json, is_deleted, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(tenant_id, logical_source_key) DO UPDATE SET
                    source_type=excluded.source_type,
                    original_filename=excluded.original_filename,
                    canonical_url=excluded.canonical_url,
                    title=excluded.title,
                    current_version_id=excluded.current_version_id,
                    version_number=excluded.version_number,
                    chunk_count=excluded.chunk_count,
                    extraction_status=excluded.extraction_status,
                    warnings_json=excluded.warnings_json,
                    metadata_json=excluded.metadata_json,
                    is_deleted=0,
                    updated_at=excluded.updated_at
                """,
                (
                    document.document_id,
                    document.tenant_id,
                    document.logical_source_key,
                    document.source_type.value,
                    document.original_filename,
                    document.canonical_url,
                    document.title,
                    version.version_id,
                    version.version_number,
                    len(chunks),
                    version.extraction_status.value,
                    json.dumps([w.model_dump() for w in version.warnings]),
                    json.dumps(document.metadata),
                    _dt_to_iso(document.created_at) or now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO document_versions(
                    version_id, document_id, tenant_id, version_number, content_hash,
                    parser_name, parser_version, extraction_status, warnings_json,
                    metadata_json, etag, last_modified, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    version.version_id,
                    document.document_id,
                    document.tenant_id,
                    version.version_number,
                    version.content_hash,
                    version.parser_name,
                    version.parser_version,
                    version.extraction_status.value,
                    json.dumps([w.model_dump() for w in version.warnings]),
                    json.dumps(version.metadata),
                    version.etag,
                    version.last_modified,
                    now,
                ),
            )
            # Replace active chunks for this document so superseded versions are never retrieved.
            conn.execute(
                "DELETE FROM chunks WHERE tenant_id = ? AND document_id = ?;",
                (document.tenant_id, document.document_id),
            )
            if chunks:
                matrix = np.asarray(embeddings, dtype=np.float32)
                rows = [
                    (
                        chunk.chunk_id,
                        chunk.tenant_id,
                        chunk.document_id,
                        chunk.document_version_id,
                        chunk.chunk_index,
                        chunk.text,
                        chunk.token_count,
                        chunk.content_hash,
                        matrix[idx].tobytes(),
                        chunk.embedding_model,
                        chunk.embedding_version,
                        chunk.embedding_dim,
                        chunk.provenance.model_dump_json(),
                        now,
                    )
                    for idx, chunk in enumerate(chunks)
                ]
                conn.executemany(
                    """
                    INSERT INTO chunks(
                        chunk_id, tenant_id, document_id, document_version_id,
                        chunk_index, text, token_count, content_hash, embedding,
                        embedding_model, embedding_version, embedding_dim,
                        provenance_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    rows,
                )
            self._bump_index_version(conn, document.tenant_id, emb_model, emb_version, emb_dim, now)

    @staticmethod
    def _assert_index_compatibility(
        conn: sqlite3.Connection,
        tenant_id: str,
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
    ) -> None:
        state = conn.execute(
            """
            SELECT embedding_model, embedding_version, embedding_dim
            FROM tenant_index_state
            WHERE tenant_id = ?;
            """,
            (tenant_id,),
        ).fetchone()
        chunk_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM chunks WHERE tenant_id = ?;",
            (tenant_id,),
        ).fetchone()["cnt"]
        if state is None or chunk_count == 0 or not state["embedding_model"]:
            return
        if (
            state["embedding_model"] != embedding_model
            or state["embedding_version"] != embedding_version
            or int(state["embedding_dim"]) != embedding_dim
        ):
            raise EmbeddingIndexMismatchError(
                "Embedding model/version/dimension does not match existing tenant index. "
                "Run reindex before ingesting with a different embedding configuration.",
                details={
                    "existing_model": state["embedding_model"],
                    "existing_version": state["embedding_version"],
                    "existing_dim": int(state["embedding_dim"]),
                    "new_model": embedding_model,
                    "new_version": embedding_version,
                    "new_dim": embedding_dim,
                },
            )

    @staticmethod
    def _bump_index_version(
        conn: sqlite3.Connection,
        tenant_id: str,
        embedding_model: str | None,
        embedding_version: str | None,
        embedding_dim: int | None,
        now_iso: str,
    ) -> None:
        existing = conn.execute(
            """
            SELECT index_version, embedding_model, embedding_version, embedding_dim
            FROM tenant_index_state WHERE tenant_id = ?;
            """,
            (tenant_id,),
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO tenant_index_state(
                    tenant_id, index_version, embedding_model,
                    embedding_version, embedding_dim, updated_at
                ) VALUES (?, 1, ?, ?, ?, ?);
                """,
                (tenant_id, embedding_model, embedding_version, embedding_dim, now_iso),
            )
            return
        remaining = conn.execute(
            "SELECT COUNT(*) AS cnt FROM chunks WHERE tenant_id = ?;", (tenant_id,)
        ).fetchone()["cnt"]
        if remaining == 0 and embedding_model is None:
            model_val = None
            ver_val = None
            dim_val = None
        else:
            model_val = embedding_model or existing["embedding_model"]
            ver_val = embedding_version or existing["embedding_version"]
            dim_val = embedding_dim if embedding_dim is not None else existing["embedding_dim"]
        conn.execute(
            """
            UPDATE tenant_index_state
            SET index_version = index_version + 1,
                embedding_model = ?,
                embedding_version = ?,
                embedding_dim = ?,
                updated_at = ?
            WHERE tenant_id = ?;
            """,
            (model_val, ver_val, dim_val, now_iso, tenant_id),
        )


class ChunkRepository(VectorChunkStore):
    def __init__(self, db: Database) -> None:
        self.db = db

    def count_tenant_chunks(self, tenant_id: str) -> int:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE tenant_id = ?;", (tenant_id,)
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_index_version(self, tenant_id: str) -> int:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT index_version FROM tenant_index_state WHERE tenant_id = ?;",
                (tenant_id,),
            ).fetchone()
        return int(row["index_version"]) if row else 0

    def load_tenant_vectors(
        self,
        tenant_id: str,
        *,
        document_ids: list[str] | None = None,
    ) -> tuple[int, list[ChunkRecord], np.ndarray]:
        with self.db.connection() as conn:
            state = conn.execute(
                "SELECT index_version FROM tenant_index_state WHERE tenant_id = ?;",
                (tenant_id,),
            ).fetchone()
            index_version = int(state["index_version"]) if state else 0

            params: list[Any] = [tenant_id]
            doc_clause = ""
            if document_ids is not None:
                if not document_ids:
                    return index_version, [], np.empty((0, 0), dtype=np.float32)
                placeholders = ",".join("?" for _ in document_ids)
                doc_clause = f" AND c.document_id IN ({placeholders})"
                params.extend(document_ids)

            sql = (
                "SELECT c.* FROM chunks c "  # noqa: S608  # doc_clause has only '?' placeholders
                "JOIN documents d "
                "  ON d.document_id = c.document_id "
                " AND d.current_version_id = c.document_version_id "
                "WHERE c.tenant_id = ? AND d.tenant_id = ? AND d.is_deleted = 0"
                f"{doc_clause} "
                "ORDER BY c.document_id, c.chunk_index;"
            )
            rows = conn.execute(sql, [tenant_id, tenant_id, *params[1:]]).fetchall()

        if not rows:
            return index_version, [], np.empty((0, 0), dtype=np.float32)

        chunks: list[ChunkRecord] = []
        vectors: list[np.ndarray] = []
        expected_sig = (
            rows[0]["embedding_model"],
            rows[0]["embedding_version"],
            int(rows[0]["embedding_dim"]),
        )
        for row in rows:
            sig = (row["embedding_model"], row["embedding_version"], int(row["embedding_dim"]))
            if sig != expected_sig:
                raise EmbeddingIndexMismatchError(
                    "Mixed embedding model/version/dimension detected in tenant index."
                )
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            vectors.append(vec)
            chunks.append(
                ChunkRecord(
                    chunk_id=row["chunk_id"],
                    tenant_id=row["tenant_id"],
                    document_id=row["document_id"],
                    document_version_id=row["document_version_id"],
                    chunk_index=int(row["chunk_index"]),
                    text=row["text"],
                    token_count=int(row["token_count"]),
                    content_hash=row["content_hash"],
                    provenance=Provenance.model_validate_json(row["provenance_json"]),
                    embedding_model=row["embedding_model"],
                    embedding_version=row["embedding_version"],
                    embedding_dim=int(row["embedding_dim"]),
                    created_at=_iso_to_dt(row["created_at"]) or datetime.now(UTC),
                )
            )
        matrix = np.vstack(vectors).astype(np.float32, copy=False)
        return index_version, chunks, matrix

    def replace_tenant_embeddings(
        self,
        *,
        tenant_id: str,
        chunk_ids: list[str],
        embeddings: np.ndarray,
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
        expected_index_version: int | None = None,
    ) -> None:
        now = _now_iso()
        matrix = np.asarray(embeddings, dtype=np.float32)
        with self.db.transaction() as conn:
            if expected_index_version is not None:
                row = conn.execute(
                    "SELECT index_version FROM tenant_index_state WHERE tenant_id = ?;",
                    (tenant_id,),
                ).fetchone()
                current_version = int(row["index_version"]) if row else 0
                if current_version != expected_index_version:
                    raise EmbeddingIndexMismatchError(
                        "Tenant index changed concurrently during reindex; retry operation.",
                        details={
                            "expected_version": expected_index_version,
                            "current_version": current_version,
                        },
                    )
            conn.executemany(
                """
                UPDATE chunks
                SET embedding = ?, embedding_model = ?, embedding_version = ?, embedding_dim = ?
                WHERE tenant_id = ? AND chunk_id = ?;
                """,
                [
                    (
                        matrix[idx].tobytes(),
                        embedding_model,
                        embedding_version,
                        embedding_dim,
                        tenant_id,
                        cid,
                    )
                    for idx, cid in enumerate(chunk_ids)
                ],
            )
            DocumentRepository._bump_index_version(
                conn, tenant_id, embedding_model, embedding_version, embedding_dim, now
            )


class SessionRepository:
    def __init__(self, db: Database, *, ttl_seconds: int = 86400) -> None:
        self.db = db
        self.ttl_seconds = ttl_seconds

    def prune_expired(self) -> int:
        now = _now_iso()
        with self.db.transaction() as conn:
            cursor = conn.execute("DELETE FROM sessions WHERE expires_at <= ?;", (now,))
            return cursor.rowcount

    def get_session(self, tenant_id: str, session_id: str) -> SessionRecord | None:
        self.prune_expired()
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE tenant_id = ? AND session_id = ?;",
                (tenant_id, session_id),
            ).fetchone()
        return self._row_to_session(row) if row else None

    def create_or_get_session(
        self, tenant_id: str, principal_id: str, session_id: str
    ) -> SessionRecord:
        self.prune_expired()
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        expires = (now_dt + timedelta(seconds=self.ttl_seconds)).isoformat()
        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?;", (session_id,)
            ).fetchone()
            if existing is not None:
                if existing["tenant_id"] != tenant_id:
                    raise AuthorizationError("Session belongs to another tenant.")
                conn.execute(
                    "UPDATE sessions SET updated_at = ?, expires_at = ? WHERE session_id = ?;",
                    (now, expires, session_id),
                )
                row = conn.execute(
                    "SELECT * FROM sessions WHERE tenant_id = ? AND session_id = ?;",
                    (tenant_id, session_id),
                ).fetchone()
                return self._row_to_session(row)
            conn.execute(
                """
                INSERT INTO sessions(
                    session_id, tenant_id, principal_id, title,
                    turn_count, total_chars, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, NULL, 0, 0, ?, ?, ?);
                """,
                (session_id, tenant_id, principal_id, now, now, expires),
            )
            row = conn.execute(
                "SELECT * FROM sessions WHERE tenant_id = ? AND session_id = ?;",
                (tenant_id, session_id),
            ).fetchone()
        return self._row_to_session(row)

    def append_turn(
        self,
        turn: TurnRecord,
        *,
        max_turns: int,
        max_history_chars: int,
    ) -> SessionRecord:
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        expires = (now_dt + timedelta(seconds=self.ttl_seconds)).isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO turns(
                    turn_id, session_id, tenant_id, turn_index, original_query,
                    rewritten_query, rewrite_reason, answer, status,
                    evidence_ids_json, citations_json, provider, model, finish_reason,
                    verification_status, token_usage_json, latencies_ms_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    turn.turn_id,
                    turn.session_id,
                    turn.tenant_id,
                    turn.turn_index,
                    turn.original_query,
                    turn.rewritten_query,
                    turn.rewrite_reason,
                    turn.answer,
                    turn.status.value,
                    json.dumps(turn.evidence_ids),
                    json.dumps([c.model_dump(mode="json") for c in turn.citations]),
                    turn.provider.value if turn.provider else None,
                    turn.model,
                    turn.finish_reason,
                    turn.verification_status.value,
                    turn.token_usage.model_dump_json(),
                    turn.latencies_ms.model_dump_json(),
                    _dt_to_iso(turn.created_at) or now,
                ),
            )
            # Enforce turn count and character bounds by dropping oldest turns first.
            rows = conn.execute(
                """
                SELECT turn_id, length(original_query) + length(answer) AS sz
                FROM turns
                WHERE tenant_id = ? AND session_id = ?
                ORDER BY turn_index ASC;
                """,
                (turn.tenant_id, turn.session_id),
            ).fetchall()
            total_chars = sum(int(r["sz"]) for r in rows)
            to_drop: list[str] = []
            idx = 0
            while (len(rows) - idx) > max_turns or (
                total_chars > max_history_chars and (len(rows) - idx) > 1
            ):
                to_drop.append(rows[idx]["turn_id"])
                total_chars -= int(rows[idx]["sz"])
                idx += 1
            if to_drop:
                placeholders = ",".join("?" for _ in to_drop)
                conn.execute(
                    f"DELETE FROM turns WHERE tenant_id = ? AND turn_id IN ({placeholders});",  # noqa: S608
                    [turn.tenant_id, *to_drop],
                )
            conn.execute(
                """
                UPDATE sessions
                SET turn_count = ?, total_chars = ?, updated_at = ?, expires_at = ?,
                    title = COALESCE(title, ?)
                WHERE tenant_id = ? AND session_id = ?;
                """,
                (
                    len(rows) - len(to_drop),
                    max(0, total_chars),
                    now,
                    expires,
                    turn.original_query[:80],
                    turn.tenant_id,
                    turn.session_id,
                ),
            )
            updated = conn.execute(
                "SELECT * FROM sessions WHERE tenant_id = ? AND session_id = ?;",
                (turn.tenant_id, turn.session_id),
            ).fetchone()
        return self._row_to_session(updated)

    def get_turns(
        self, tenant_id: str, session_id: str, limit: int | None = None
    ) -> list[TurnRecord]:
        with self.db.connection() as conn:
            if limit is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM turns
                        WHERE tenant_id = ? AND session_id = ?
                        ORDER BY turn_index DESC
                        LIMIT ?
                    ) ORDER BY turn_index ASC;
                    """,
                    (tenant_id, session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM turns
                    WHERE tenant_id = ? AND session_id = ?
                    ORDER BY turn_index ASC;
                    """,
                    (tenant_id, session_id),
                ).fetchall()
        return [self._row_to_turn(row) for row in rows]

    def delete_session(self, tenant_id: str, session_id: str) -> bool:
        with self.db.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE tenant_id = ? AND session_id = ?;",
                (tenant_id, session_id),
            )
            return cursor.rowcount > 0

    def next_turn_index(self, tenant_id: str, session_id: str) -> int:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT MAX(turn_index) AS max_idx FROM turns WHERE tenant_id = ? AND session_id = ?;",
                (tenant_id, session_id),
            ).fetchone()
        return int(row["max_idx"]) + 1 if row and row["max_idx"] is not None else 1

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            session_id=row["session_id"],
            tenant_id=row["tenant_id"],
            principal_id=row["principal_id"],
            title=row["title"],
            turn_count=int(row["turn_count"]),
            total_chars=int(row["total_chars"]),
            created_at=_iso_to_dt(row["created_at"]) or datetime.now(UTC),
            updated_at=_iso_to_dt(row["updated_at"]) or datetime.now(UTC),
            expires_at=_iso_to_dt(row["expires_at"]) or datetime.now(UTC),
        )

    @staticmethod
    def _row_to_turn(row: sqlite3.Row) -> TurnRecord:
        citations_raw = json.loads(row["citations_json"] or "[]")
        return TurnRecord(
            turn_id=row["turn_id"],
            session_id=row["session_id"],
            tenant_id=row["tenant_id"],
            turn_index=int(row["turn_index"]),
            original_query=row["original_query"],
            rewritten_query=row["rewritten_query"],
            rewrite_reason=row["rewrite_reason"],
            answer=row["answer"],
            status=QueryStatus(row["status"]),
            evidence_ids=json.loads(row["evidence_ids_json"] or "[]"),
            citations=[Citation.model_validate(c) for c in citations_raw],
            provider=ProviderId(row["provider"]) if row["provider"] else None,
            model=row["model"],
            finish_reason=row["finish_reason"],
            verification_status=VerificationStatus(row["verification_status"]),
            token_usage=TokenUsage.model_validate_json(row["token_usage_json"] or "{}"),
            latencies_ms=StageLatenciesMs.model_validate_json(row["latencies_ms_json"] or "{}"),
            created_at=_iso_to_dt(row["created_at"]) or datetime.now(UTC),
        )


class JobRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def get_by_idempotency_key(
        self, tenant_id: str, idempotency_key: str
    ) -> IngestionJobRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM ingestion_jobs
                WHERE tenant_id = ? AND idempotency_key = ?;
                """,
                (tenant_id, idempotency_key),
            ).fetchone()
        return self._row_to_job(row) if row else None

    def create(self, job: IngestionJobRecord) -> IngestionJobRecord:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs(
                    job_id, tenant_id, principal_id, idempotency_key,
                    source_type, source_descriptor, status, progress,
                    document_id, document_version_id, deduplicated, chunk_count,
                    warnings_json, error_code, error_message, created_at,
                    started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    job.job_id,
                    job.tenant_id,
                    job.principal_id,
                    job.idempotency_key,
                    job.source_type.value,
                    job.source_descriptor,
                    job.status.value,
                    job.progress,
                    job.document_id,
                    job.document_version_id,
                    int(job.deduplicated),
                    job.chunk_count,
                    json.dumps([w.model_dump() for w in job.warnings]),
                    job.error_code,
                    job.error_message,
                    _dt_to_iso(job.created_at) or _now_iso(),
                    _dt_to_iso(job.started_at),
                    _dt_to_iso(job.finished_at),
                ),
            )
        return job

    def get_job(self, tenant_id: str, job_id: str) -> IngestionJobRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE tenant_id = ? AND job_id = ?;",
                (tenant_id, job_id),
            ).fetchone()
        return self._row_to_job(row) if row else None

    def update(self, job: IngestionJobRecord) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = ?, progress = ?, document_id = ?,
                    document_version_id = ?, deduplicated = ?, chunk_count = ?,
                    warnings_json = ?, error_code = ?, error_message = ?,
                    started_at = ?, finished_at = ?
                WHERE tenant_id = ? AND job_id = ?;
                """,
                (
                    job.status.value,
                    job.progress,
                    job.document_id,
                    job.document_version_id,
                    int(job.deduplicated),
                    job.chunk_count,
                    json.dumps([w.model_dump() for w in job.warnings]),
                    job.error_code,
                    job.error_message,
                    _dt_to_iso(job.started_at),
                    _dt_to_iso(job.finished_at),
                    job.tenant_id,
                    job.job_id,
                ),
            )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> IngestionJobRecord:
        warnings_raw = json.loads(row["warnings_json"] or "[]")
        return IngestionJobRecord(
            job_id=row["job_id"],
            tenant_id=row["tenant_id"],
            principal_id=row["principal_id"],
            idempotency_key=row["idempotency_key"],
            source_type=SourceType(row["source_type"]),
            source_descriptor=row["source_descriptor"],
            status=JobStatus(row["status"]),
            progress=float(row["progress"]),
            document_id=row["document_id"],
            document_version_id=row["document_version_id"],
            deduplicated=bool(row["deduplicated"]),
            chunk_count=int(row["chunk_count"]),
            warnings=[ExtractionWarning.model_validate(w) for w in warnings_raw],
            error_code=row["error_code"],
            error_message=row["error_message"],
            created_at=_iso_to_dt(row["created_at"]) or datetime.now(UTC),
            started_at=_iso_to_dt(row["started_at"]),
            finished_at=_iso_to_dt(row["finished_at"]),
        )


class EvaluationRunRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, run: EvaluationRunRecord) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs(
                    run_id, git_commit, dataset_name, dataset_version, dataset_hash,
                    split, config_hash, provider, model, prompt_version,
                    started_at, finished_at, result_paths_json, summary_metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    finished_at=excluded.finished_at,
                    result_paths_json=excluded.result_paths_json,
                    summary_metrics_json=excluded.summary_metrics_json
                """,
                (
                    run.run_id,
                    run.git_commit,
                    run.dataset_name,
                    run.dataset_version,
                    run.dataset_hash,
                    run.split,
                    run.config_hash,
                    run.provider,
                    run.model,
                    run.prompt_version,
                    _dt_to_iso(run.started_at) or _now_iso(),
                    _dt_to_iso(run.finished_at),
                    json.dumps(run.result_paths),
                    json.dumps(run.summary_metrics),
                ),
            )
