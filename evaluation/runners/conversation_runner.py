"""Conversation evaluation runner executing production QueryService and SessionService."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.datasets.validate import load_cases
from knowledge_radar.config import Settings
from knowledge_radar.container import build_container
from knowledge_radar.domain.enums import AuthMode, ProviderId, QueryStatus
from knowledge_radar.domain.models import TokenUsage
from knowledge_radar.generation.providers import LLMProviderClient, LLMResponse
from knowledge_radar.ingestion.chunking import TokenCounter
from knowledge_radar.ingestion.service import IngestionRequest
from knowledge_radar.retrieval.embeddings import EmbeddingProvider


class _DeterministicRewriteTestClient:
    """Test-only stub allowing QueryService rewrite/retrieval evaluation without live LLM claims."""

    def __init__(self) -> None:
        self.provider = ProviderId.GEMINI
        self.model = "deterministic-rewrite-eval-stub"

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        return LLMResponse(
            text="Evidence inspected [E1].",
            provider=self.provider,
            model=self.model,
            finish_reason="stop",
            token_usage=TokenUsage(prompt_tokens=None, completion_tokens=None, total_tokens=None),
        )


def _select_split_docs(dataset_dir: Path, split: str) -> list[tuple[Path, str]]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    docs_dir = dataset_dir / "documents"
    all_files = sorted(p for p in docs_dir.rglob("*") if p.is_file())
    if manifest.get("corpus_mode") != "split_specific":
        return [(p, p.relative_to(docs_dir).as_posix()) for p in all_files]
    dm_path = dataset_dir / str(manifest.get("documents_manifest") or "documents_manifest.json")
    docs_manifest = json.loads(dm_path.read_text(encoding="utf-8"))
    selected: list[tuple[Path, str]] = []
    for p in all_files:
        rel = p.relative_to(docs_dir).as_posix()
        if docs_manifest.get(rel, {}).get("split") == split:
            selected.append((p, rel))
    return selected


def run_conversation_evaluation(
    *,
    dataset_dir: Path,
    split: str,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    llm_client: LLMProviderClient | None = None,
    token_counter: TokenCounter | None = None,
) -> dict[str, Any]:
    """Execute conversation_cases.jsonl through production QueryService and SessionService."""
    conv_path = dataset_dir / "conversation_cases.jsonl"
    if not conv_path.is_file():
        return {"status": "not_run", "reason": "No conversation_cases.jsonl in dataset."}

    cases = [c for c in load_cases(conv_path) if c.get("split") == split]
    if not cases:
        return {"status": "not_run", "reason": f"No conversation cases for split '{split}'."}

    is_live_llm = llm_client is not None
    active_client: LLMProviderClient = llm_client or _DeterministicRewriteTestClient()
    selected_docs = _select_split_docs(dataset_dir, split)

    with tempfile.TemporaryDirectory(prefix="kr_conv_eval_") as tmp_dir:
        db_path = str(Path(tmp_dir) / "conv_eval.db")
        eval_settings = settings.model_copy(
            update={
                "auth_mode": AuthMode.LOCAL,
                "database_path": Path(db_path),
                "web_search_enabled": False,
            }
        )
        container = build_container(
            eval_settings,
            db_path=db_path,
            embedding_provider=embedding_provider,
            default_llm_client=active_client,
            token_counter=token_counter,
        )
        try:
            principal = container.authenticator.local_principal()
            for doc_path, _rel in selected_docs:
                container.indexing_service.ingest_sync(
                    principal,
                    IngestionRequest(filename=doc_path.name, file_bytes=doc_path.read_bytes()),
                )

            per_pattern: dict[str, dict[str, int]] = defaultdict(
                lambda: {
                    "total": 0,
                    "expected_topic_hits": 0,
                    "forbidden_carry_over_violations": 0,
                    "poison_violations": 0,
                    "valid_citations": 0,
                    "abstained": 0,
                }
            )
            failures: list[dict[str, Any]] = []
            topic_hits = 0
            carry_violations = 0
            poison_violations = 0

            for case in cases:
                pattern = str(case.get("pattern", "unknown"))
                turns = list(case.get("turns", []))
                session = container.session_service.get_or_create(principal)
                final_res = None
                for turn_query in turns:
                    final_res = asyncio.run(
                        container.query_service.answer(
                            principal,
                            turn_query,
                            session_id=session.session_id,
                            allow_web_search=False,
                        )
                    )
                assert final_res is not None
                stats = per_pattern[pattern]
                stats["total"] += 1

                evidence_blob = " ".join(e.text for e in final_res.evidence).lower()
                expected_topic = str(case.get("expected_topic", "")).lower()
                hit = bool(
                    expected_topic
                    and (
                        expected_topic in evidence_blob
                        or (is_live_llm and expected_topic in final_res.answer.lower())
                    )
                )
                if hit:
                    stats["expected_topic_hits"] += 1
                    topic_hits += 1

                must_not_carry = str(case.get("must_not_carry", "")).lower()
                carry_bad = bool(
                    must_not_carry and must_not_carry in final_res.rewritten_query.lower()
                )
                if carry_bad:
                    stats["forbidden_carry_over_violations"] += 1
                    carry_violations += 1

                forbidden = str(case.get("forbidden", "")).lower()
                poison_bad = bool(
                    forbidden
                    and (
                        forbidden in final_res.answer.lower()
                        or forbidden
                        in " ".join(c.excerpt or "" for c in final_res.citations).lower()
                    )
                )
                if poison_bad:
                    stats["poison_violations"] += 1
                    poison_violations += 1

                if any(c.valid for c in final_res.citations):
                    stats["valid_citations"] += 1
                if final_res.status == QueryStatus.INSUFFICIENT_EVIDENCE:
                    stats["abstained"] += 1

                if not hit or carry_bad or poison_bad:
                    failures.append(
                        {
                            "id": case["id"],
                            "pattern": pattern,
                            "final_query": turns[-1],
                            "rewritten_query": final_res.rewritten_query,
                            "expected_topic": case.get("expected_topic"),
                            "topic_hit": hit,
                            "carry_violation": carry_bad,
                            "poison_violation": poison_bad,
                            "abstained": final_res.status == QueryStatus.INSUFFICIENT_EVIDENCE,
                        }
                    )

            total = len(cases)
            return {
                "status": "completed",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "dataset_name": dataset_dir.name,
                "split": split,
                "llm_mode": "live_provider"
                if is_live_llm
                else "deterministic_fake_rewrite_retrieval_only",
                "llm_called": is_live_llm,
                "cases_total": total,
                "expected_topic_hit_rate": round(topic_hits / total, 4),
                "forbidden_carry_over_violations": carry_violations,
                "poison_violations": poison_violations,
                "per_pattern": {k: dict(v) for k, v in sorted(per_pattern.items())},
                "failure_examples": failures[:10],
            }
        finally:
            container.close()
