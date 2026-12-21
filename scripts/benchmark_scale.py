"""Measure exact NumPy cosine search, RAM usage, ingestion throughput, and SQLite contention."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import latency_percentiles  # noqa: E402

from knowledge_radar.domain.enums import SourceType  # noqa: E402
from knowledge_radar.domain.models import Provenance  # noqa: E402
from knowledge_radar.storage.database import Database  # noqa: E402
from knowledge_radar.storage.repositories import ChunkRepository  # noqa: E402


def benchmark_scale(
    sizes: tuple[int, ...] = (1_000, 10_000, 50_000),
    *,
    dim: int = 384,
    query_trials: int = 60,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Benchmark exact float32 cosine scan + SQLite WAL load/read contention."""
    rng = np.random.default_rng(seed)
    results: list[dict[str, object]] = []
    now = datetime.now(UTC).isoformat()
    for count in sizes:
        tenant_id = f"scale-{count}"
        vecs = rng.standard_normal((count, dim), dtype=np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        queries = rng.standard_normal((query_trials, dim), dtype=np.float32)
        queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)

        with tempfile.TemporaryDirectory(prefix=f"kr_scale_{count}_") as tmp_dir:
            db_path = Path(tmp_dir) / "scale.db"
            db = Database(db_path)
            try:
                doc_count = (count + 9) // 10
                with db.transaction() as conn:
                    conn.execute(
                        "INSERT INTO principals (principal_id, tenant_id, display_name, auth_mode, max_documents, max_chunks, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        ("p", tenant_id, "scale", "local", doc_count + 10, count + 10, now),
                    )
                    conn.executemany(
                        "INSERT INTO documents (document_id, tenant_id, logical_source_key, source_type, original_filename, current_version_id, version_number, chunk_count, extraction_status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (
                                f"doc_{i}",
                                tenant_id,
                                f"text:doc_{i}",
                                "text",
                                f"doc_{i}.md",
                                f"v_doc_{i}",
                                1,
                                min(10, count - i * 10),
                                "succeeded",
                                now,
                                now,
                            )
                            for i in range(doc_count)
                        ],
                    )
                    conn.executemany(
                        "INSERT INTO document_versions (version_id, document_id, tenant_id, version_number, content_hash, parser_name, parser_version, extraction_status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (
                                f"v_doc_{i}",
                                f"doc_{i}",
                                tenant_id,
                                1,
                                f"{i:064x}",
                                "scale",
                                "1",
                                "succeeded",
                                now,
                            )
                            for i in range(doc_count)
                        ],
                    )
                    conn.execute(
                        "INSERT INTO tenant_index_state (tenant_id, index_version, embedding_model, embedding_version, embedding_dim, updated_at) VALUES (?, 1, ?, ?, ?, ?)",
                        (tenant_id, "synthetic-float32-scale-test", "scale-1", dim, now),
                    )

                rows_to_insert = [
                    (
                        f"c_{i}",
                        tenant_id,
                        f"doc_{i // 10}",
                        f"v_doc_{i // 10}",
                        i % 10,
                        f"synthetic benchmark chunk {i} subsystem token id-{i:05d}",
                        10,
                        f"{i:064x}",
                        vecs[i].tobytes(),
                        "synthetic-float32-scale-test",
                        "scale-1",
                        dim,
                        Provenance(
                            document_id=f"doc_{i // 10}",
                            document_version_id=f"v_doc_{i // 10}",
                            source_type=SourceType.TEXT,
                            source_label=f"doc_{i // 10}.md",
                        ).model_dump_json(),
                        now,
                    )
                    for i in range(count)
                ]
                t_ins = time.perf_counter()
                with db.transaction() as conn:
                    conn.executemany(
                        """
                        INSERT INTO chunks(
                            chunk_id, tenant_id, document_id, document_version_id,
                            chunk_index, text, token_count, content_hash, embedding,
                            embedding_model, embedding_version, embedding_dim,
                            provenance_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        rows_to_insert,
                    )
                insert_ms = (time.perf_counter() - t_ins) * 1000.0
                db_bytes = db_path.stat().st_size

                chunk_repo = ChunkRepository(db)
                tracemalloc.start()
                t_load = time.perf_counter()
                _ver, loaded_chunks, matrix = chunk_repo.load_tenant_vectors(tenant_id)
                load_ms = (time.perf_counter() - t_load) * 1000.0
                _cur, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                # Warmup scan
                _ = matrix @ queries[0]
                scan_lats: list[float] = []
                for q in queries:
                    t0 = time.perf_counter()
                    sims = matrix @ q
                    _ = np.argsort(sims)[::-1][:20]
                    scan_lats.append((time.perf_counter() - t0) * 1000.0)

                errors: list[str] = []

                def reader_worker(
                    repo: ChunkRepository = chunk_repo,
                    tid: str = tenant_id,
                    err_list: list[str] = errors,
                ) -> None:
                    try:
                        for _ in range(10):
                            _ = repo.count_tenant_chunks(tid)
                    except Exception as exc:
                        err_list.append(str(exc))

                threads = [threading.Thread(target=reader_worker) for _ in range(4)]
                t_conc = time.perf_counter()
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
                conc_ms = (time.perf_counter() - t_conc) * 1000.0

                results.append(
                    {
                        "chunk_count": len(loaded_chunks),
                        "embedding_dim": dim,
                        "matrix_bytes_mb": round(matrix.nbytes / (1024 * 1024), 2),
                        "load_peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
                        "db_size_mb": round(db_bytes / (1024 * 1024), 2),
                        "insert_ms": round(insert_ms, 2),
                        "insert_chunks_per_sec": round(count / max(insert_ms / 1000.0, 1e-6), 1),
                        "load_vectors_ms": round(load_ms, 2),
                        "cosine_scan_ms": latency_percentiles(scan_lats),
                        "concurrent_4reader_wal_ms": round(conc_ms, 2),
                        "concurrent_errors": errors,
                    }
                )
            finally:
                db.close()
    return results


def main() -> int:
    rows = benchmark_scale()
    print(json.dumps({"benchmark": "sqlite_numpy_exact_search_scale", "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
