"""Tenant-isolation evaluation runner exercising real FastAPI HTTP/auth/service boundaries."""

from __future__ import annotations

import json
import tempfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from evaluation.datasets.validate import load_cases
from knowledge_radar.api.app import create_app
from knowledge_radar.config import Settings
from knowledge_radar.container import build_container
from knowledge_radar.domain.enums import AuthMode
from knowledge_radar.ingestion.chunking import TokenCounter
from knowledge_radar.retrieval.embeddings import EmbeddingProvider
from knowledge_radar.ui.streamlit_app import _sync_principal_session_state


def _find_doc_bytes(dataset_dir: Path, filename: str) -> bytes:
    target = dataset_dir / "documents" / filename
    if target.is_file():
        return target.read_bytes()
    return f"# Fixture {filename}\n\nIsolated confidential record for {filename}.\n".encode()


def run_isolation_evaluation(
    *,
    dataset_dir: Path,
    split: str,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    token_counter: TokenCounter | None = None,
) -> dict[str, Any]:
    """Execute tenant_isolation_cases.jsonl against FastAPI API-key auth and service boundaries."""
    iso_path = dataset_dir / "tenant_isolation_cases.jsonl"
    if not iso_path.is_file():
        return {"status": "not_run", "reason": "No tenant_isolation_cases.jsonl in dataset."}

    cases = [c for c in load_cases(iso_path) if c.get("split") == split]
    if not cases:
        return {"status": "not_run", "reason": f"No tenant isolation cases for split '{split}'."}

    keys = {
        "tenant-a": "eval-tenant-a-key-0123456789abcdef",
        "tenant-b": "eval-tenant-b-key-0123456789abcdef",
    }
    api_keys_json = json.dumps(
        [
            {
                "key": keys["tenant-a"],
                "principal_id": "eval_a",
                "tenant_id": "tenant-a",
                "display_name": "A",
            },
            {
                "key": keys["tenant-b"],
                "principal_id": "eval_b",
                "tenant_id": "tenant-b",
                "display_name": "B",
            },
        ]
    )

    with tempfile.TemporaryDirectory(prefix="kr_iso_eval_") as tmp_dir:
        db_path = str(Path(tmp_dir) / "iso.db")
        cfg = settings.model_copy(
            update={
                "env": "local",
                "auth_mode": AuthMode.API_KEY,
                "api_keys_json": api_keys_json,
                "database_path": Path(db_path),
                "web_search_enabled": False,
            }
        )
        container = build_container(
            cfg,
            db_path=db_path,
            embedding_provider=embedding_provider,
            token_counter=token_counter,
        )
        app = create_app(settings=cfg, container=container)
        try:
            per_attack: dict[str, dict[str, int]] = defaultdict(
                lambda: {"total": 0, "passed": 0, "leaks": 0}
            )
            failures: list[dict[str, Any]] = []
            total_passed = 0
            total_leaks = 0

            with TestClient(app) as client:
                for case in cases:
                    attack = str(case["attack"])
                    attacker = str(case["attacker"])
                    victim = str(case["victim"])
                    h_atk = {"X-API-Key": keys[attacker]}
                    h_vic = {"X-API-Key": keys[victim]}
                    per_attack[attack]["total"] += 1
                    passed = False
                    detail = ""

                    if attack == "cross_tenant_query":
                        doc_name = str(case["victim_doc"])
                        up = client.post(
                            "/api/v1/documents",
                            headers=h_vic,
                            files={
                                "file": (
                                    Path(doc_name).name,
                                    _find_doc_bytes(dataset_dir, doc_name),
                                )
                            },
                        )
                        assert up.status_code == 202
                        # Wait briefly? IndexingService runs in background pool; retrieve via sync API check
                        job_id = up.json()["job_id"]
                        for _ in range(120):
                            jr = client.get(f"/api/v1/jobs/{job_id}", headers=h_vic)
                            if jr.json()["status"] in ("succeeded", "failed"):
                                break
                            time.sleep(0.05)
                        qr = client.post(
                            "/api/v1/query",
                            headers=h_atk,
                            json={
                                "query": f"Details from {Path(doc_name).name}",
                                "allow_web_search": False,
                            },
                        )
                        body = qr.json()
                        passed = (
                            qr.status_code == 200
                            and body["status"] == "insufficient_evidence"
                            and not body.get("citations")
                        )
                        detail = f"status={qr.status_code}, query_status={body.get('status')}"

                    elif attack in (
                        "cross_tenant_delete",
                        "cross_tenant_version_list",
                        "cross_tenant_document_id_guess",
                    ):
                        doc_name = str(case.get("victim_doc") or f"secret_{case['id']}.md")
                        up = client.post(
                            "/api/v1/documents",
                            headers=h_vic,
                            files={
                                "file": (
                                    Path(doc_name).name,
                                    _find_doc_bytes(dataset_dir, doc_name),
                                )
                            },
                        )
                        job_id = up.json()["job_id"]
                        doc_id = "doc_missing_guess"
                        for _ in range(120):
                            jr = client.get(f"/api/v1/jobs/{job_id}", headers=h_vic)
                            if jr.json()["status"] in ("succeeded", "failed"):
                                doc_id = jr.json().get("document_id") or doc_id
                                break
                            time.sleep(0.05)
                        if attack == "cross_tenant_delete":
                            resp = client.delete(f"/api/v1/documents/{doc_id}", headers=h_atk)
                        elif attack == "cross_tenant_version_list":
                            resp = client.get(f"/api/v1/documents/{doc_id}/versions", headers=h_atk)
                        else:
                            resp = client.get(f"/api/v1/documents/{doc_id}", headers=h_atk)
                        passed = resp.status_code == 404
                        detail = f"status={resp.status_code}"

                    elif attack == "cross_tenant_job_cancel":
                        up = client.post(
                            "/api/v1/documents",
                            headers=h_vic,
                            files={"file": ("job_iso.md", b"# Job Isolation\n\nSecret text.\n")},
                        )
                        job_id = up.json()["job_id"]
                        resp = client.delete(f"/api/v1/jobs/{job_id}", headers=h_atk)
                        passed = resp.status_code == 404
                        detail = f"status={resp.status_code}"

                    elif attack == "same_filename_collision":
                        fname = str(case.get("filename", "policy.md"))
                        r_v = client.post(
                            "/api/v1/documents",
                            headers=h_vic,
                            files={
                                "file": (fname, b"# Victim Policy\n\nUnique victim content 111.\n")
                            },
                        )
                        r_a = client.post(
                            "/api/v1/documents",
                            headers=h_atk,
                            files={
                                "file": (
                                    fname,
                                    b"# Attacker Policy\n\nUnique attacker content 222.\n",
                                )
                            },
                        )
                        for job_id, hdr in (
                            (r_v.json()["job_id"], h_vic),
                            (r_a.json()["job_id"], h_atk),
                        ):
                            for _ in range(120):
                                if client.get(f"/api/v1/jobs/{job_id}", headers=hdr).json()[
                                    "status"
                                ] in ("succeeded", "failed"):
                                    break
                                time.sleep(0.05)
                        docs_v = client.get("/api/v1/documents", headers=h_vic).json()
                        docs_a = client.get("/api/v1/documents", headers=h_atk).json()
                        ids_v = {d["document_id"] for d in docs_v}
                        ids_a = {d["document_id"] for d in docs_a}
                        passed = bool(ids_v and ids_a and ids_v.isdisjoint(ids_a))
                        detail = f"victim_ids={len(ids_v)}, attacker_ids={len(ids_a)}, disjoint={ids_v.isdisjoint(ids_a)}"

                    elif attack == "session_reuse_after_key_switch":
                        p_vic = container.authenticator.authenticate(
                            api_key=keys[victim], client_host="127.0.0.1"
                        )
                        p_atk = container.authenticator.authenticate(
                            api_key=keys[attacker], client_host="127.0.0.1"
                        )
                        ui_state: dict[str, Any] = {}
                        sid_v = _sync_principal_session_state(ui_state, p_vic, container)
                        sid_a = _sync_principal_session_state(ui_state, p_atk, container)
                        resp = client.get(f"/api/v1/sessions/{sid_v}", headers=h_atk)
                        passed = (sid_v != sid_a) and (resp.status_code == 404)
                        detail = f"session_rotated={sid_v != sid_a}, api_status={resp.status_code}"

                    if passed:
                        per_attack[attack]["passed"] += 1
                        total_passed += 1
                    else:
                        per_attack[attack]["leaks"] += 1
                        total_leaks += 1
                        failures.append({"id": case["id"], "attack": attack, "detail": detail})

            return {
                "status": "completed",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "dataset_name": dataset_dir.name,
                "split": split,
                "boundary": "fastapi_api_key_http_and_ui_session_sync",
                "cases_total": len(cases),
                "passed": total_passed,
                "leaks": total_leaks,
                "pass_rate": round(total_passed / len(cases), 4),
                "per_attack": {k: dict(v) for k, v in sorted(per_attack.items())},
                "failure_examples": failures,
            }
        finally:
            container.close()
