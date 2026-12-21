"""Thin Streamlit UI calling Knowledge Radar's shared service layer directly."""

from __future__ import annotations

import asyncio
import json
from collections.abc import MutableMapping
from typing import Any

import streamlit as st

from knowledge_radar.config import PROVIDER_ALLOWLIST, get_settings, is_loopback_host
from knowledge_radar.container import AppContainer, build_container
from knowledge_radar.domain.enums import AuthMode, JobStatus, QueryStatus, VerificationStatus
from knowledge_radar.domain.models import Principal
from knowledge_radar.errors import KnowledgeRadarError
from knowledge_radar.ingestion.service import IngestionRequest
from knowledge_radar.ingestion.utils import read_bounded_stream
from knowledge_radar.ui.sanitization import escape_label, sanitize_markdown, sanitize_url


@st.cache_resource
def _get_shared_container() -> AppContainer:
    settings = get_settings()
    return build_container(settings)


def _check_local_bind_guardrail(container: AppContainer) -> bool:
    if container.settings.auth_mode != AuthMode.LOCAL:
        return True
    try:
        server_addr = st.config.get_option("server.address")
    except Exception:
        server_addr = None
    if server_addr and not is_loopback_host(str(server_addr)):
        st.error(
            f"Refusing to expose local single-user mode on non-loopback address '{server_addr}'. "
            "Set KR_AUTH_MODE=api_key with strong API keys, or bind Streamlit to 127.0.0.1."
        )
        return False
    return True


def _sync_principal_session_state(
    state: MutableMapping[Any, Any],
    principal: Principal,
    container: AppContainer,
) -> str:
    """Reset session, chat, jobs, and BYOK state whenever the authenticated principal changes."""
    fingerprint = f"{principal.tenant_id}:{principal.principal_id}"
    if state.get("kr_principal_fp") != fingerprint:
        state["kr_principal_fp"] = fingerprint
        state.pop("kr_session_id", None)
        state["kr_messages"] = []
        state["kr_active_jobs"] = []
        state.pop("kr_byok_input", None)
        state.pop("kr_update_doc_id", None)

    if "kr_session_id" not in state:
        sess = container.session_service.get_or_create(principal)
        state["kr_session_id"] = sess.session_id
    return str(state["kr_session_id"])


def _read_upload_bounded_ui(upload: Any, max_bytes: int) -> bytes:
    """Reject oversized Streamlit uploads before reading full content into memory."""
    reported_size = getattr(upload, "size", None)
    if isinstance(reported_size, int) and reported_size > max_bytes:
        raise KnowledgeRadarError(
            f"Upload '{upload.name}' exceeds limit of {max_bytes} bytes.",
            code="payload_too_large",
            status_code=413,
        )
    upload.seek(0)
    return read_bounded_stream(upload, max_bytes)


def _resolve_ui_principal(container: AppContainer) -> Principal | None:
    if container.settings.auth_mode == AuthMode.LOCAL:
        st.sidebar.warning("Local single-user mode active (loopback only).")
        return container.authenticator.local_principal()
    entered_key = st.sidebar.text_input("Access API Key", type="password", key="kr_access_api_key")
    if not entered_key:
        st.warning("Enter a valid Access API Key in the sidebar to access your tenant vault.")
        return None
    try:
        return container.authenticator.authenticate(api_key=entered_key, client_host="127.0.0.1")
    except KnowledgeRadarError as exc:
        st.error(exc.message)
        return None


def main() -> None:
    st.set_page_config(page_title="Knowledge Radar", layout="wide")
    container = _get_shared_container()
    settings = container.settings

    st.title("Knowledge Radar")
    st.caption(
        f"Hybrid Retrieval (FastEmbed `{settings.embedding_model}` + BM25 + RRF) | "
        f"Reranker: `{'enabled' if settings.reranker_enabled else 'disabled'}` | "
        f"Verifier: `{settings.verification_mode.value}`"
    )

    if not _check_local_bind_guardrail(container):
        st.stop()

    principal = _resolve_ui_principal(container)
    if principal is None:
        st.session_state.pop("kr_principal_fp", None)
        st.session_state.pop("kr_session_id", None)
        st.session_state["kr_active_jobs"] = []
        return

    session_id = _sync_principal_session_state(st.session_state, principal, container)

    with st.sidebar:
        st.header("Document Vault")
        st.caption(
            "Capabilities: PDF text/tables/OCR (when Tesseract is installed), "
            "image OCR (no vision model unless configured), static HTML webpages "
            "(no JS execution), YouTube captions (no audio transcription)."
        )
        docs = container.indexing_service.list_documents(principal)
        upload_mode = st.radio(
            "Upload Mode",
            options=["Add as new document", "Update existing document"],
            horizontal=False,
        )
        target_doc_id: str | None = None
        if upload_mode == "Update existing document":
            if docs:
                doc_options = {
                    d.document_id: (
                        f"{d.title or d.original_filename or d.document_id} "
                        f"[v{d.version_number} | {d.document_id[:10]}]"
                    )
                    for d in docs
                }
                target_doc_id = st.selectbox(
                    "Document to update",
                    options=list(doc_options.keys()),
                    format_func=lambda doc_key: escape_label(doc_options[doc_key]),
                    key="kr_update_doc_id",
                )
            else:
                st.caption("No existing documents available to update.")

        uploaded_files = st.file_uploader(
            "Upload PDF, Image, TXT, or Markdown",
            type=["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff", "txt", "md"],
            accept_multiple_files=upload_mode == "Add as new document",
        )
        urls_raw = st.text_area(
            "Webpage or YouTube URLs (one per line)",
            placeholder="https://example.com/article\nhttps://www.youtube.com/watch?v=...",
            height=90,
        )
        if st.button("Queue Ingestion", type="primary", use_container_width=True):
            files_list = (
                uploaded_files
                if isinstance(uploaded_files, list)
                else ([uploaded_files] if uploaded_files is not None else [])
            )
            active_jobs: list[str] = list(st.session_state.get("kr_active_jobs", []))
            for upload in files_list:
                try:
                    raw = _read_upload_bounded_ui(upload, settings.max_upload_bytes)
                    job = container.indexing_service.submit_ingestion(
                        principal,
                        IngestionRequest(
                            filename=upload.name,
                            file_bytes=raw,
                            document_id=target_doc_id,
                        ),
                    )
                    active_jobs.append(job.job_id)
                    st.info(f"Queued '{escape_label(upload.name)}' as job `{job.job_id[:12]}`.")
                except KnowledgeRadarError as exc:
                    st.error(f"{escape_label(upload.name)}: {exc.message}")

            for raw_line in urls_raw.splitlines():
                url = raw_line.strip()
                if not url:
                    continue
                try:
                    job = container.indexing_service.submit_ingestion(
                        principal,
                        IngestionRequest(url=url, document_id=target_doc_id),
                    )
                    active_jobs.append(job.job_id)
                    st.info(f"Queued {escape_label(url)} as job `{job.job_id[:12]}`.")
                except KnowledgeRadarError as exc:
                    st.error(f"{escape_label(url)}: {exc.message}")
            st.session_state["kr_active_jobs"] = active_jobs[-20:]

        active_job_ids: list[str] = list(st.session_state.get("kr_active_jobs", []))
        if active_job_ids:
            st.subheader("Ingestion Jobs")
            if st.button("Refresh Jobs", use_container_width=True):
                st.rerun()
            for jid in reversed(active_job_ids):
                try:
                    job_rec = container.indexing_service.get_job(principal, jid)
                except KnowledgeRadarError:
                    continue
                col_j1, col_j2 = st.columns([3, 1])
                with col_j1:
                    st.caption(
                        f"`{escape_label(job_rec.source_descriptor)}` — "
                        f"**{job_rec.status.value}** ({int(job_rec.progress * 100)}%)"
                    )
                    if job_rec.error_message:
                        st.error(escape_label(job_rec.error_message))
                    for warn in job_rec.warnings:
                        st.warning(f"{escape_label(warn.code)}: {escape_label(warn.message)}")
                with col_j2:
                    if job_rec.status in (JobStatus.QUEUED, JobStatus.RUNNING) and st.button(
                        "Cancel", key=f"cancel_{jid}"
                    ):
                        container.indexing_service.cancel_job(principal, jid)
                        st.rerun()

        st.divider()
        st.subheader("Indexed Documents")
        if not docs:
            st.caption("No documents indexed for this tenant.")
        for doc in docs:
            title_lbl = escape_label(
                doc.title or doc.original_filename or doc.canonical_url or doc.document_id
            )
            meta_parts = [
                f"id={doc.document_id[:10]}",
                doc.source_type.value,
                f"v{doc.version_number}",
                f"{doc.chunk_count} chunks",
            ]
            if doc.original_filename:
                meta_parts.append(escape_label(doc.original_filename))
            col_a, col_b = st.columns([4, 1])
            with col_a:
                st.write(title_lbl)
                st.caption(
                    " | ".join(meta_parts)
                    + f" | updated {doc.updated_at.strftime('%Y-%m-%d %H:%M')}"
                )
            with col_b:
                if st.button("Del", key=f"del_{doc.document_id}"):
                    container.indexing_service.delete_document(principal, doc.document_id)
                    st.rerun()
            with st.expander("Versions", expanded=False):
                versions = container.indexing_service.list_document_versions(
                    principal, doc.document_id
                )
                for ver in versions:
                    st.caption(
                        f"v{ver.version_number} | {ver.extraction_status.value} | "
                        f"hash={ver.content_hash[:12]} | {ver.parser_name}/{ver.parser_version}"
                    )

        st.divider()
        st.header("Provider Settings")
        provider_options = list(PROVIDER_ALLOWLIST.keys())
        selected_provider = st.selectbox(
            "Provider (fixed server allowlist)",
            options=provider_options,
            format_func=lambda p: PROVIDER_ALLOWLIST[p].display_name,
        )
        allowed_models = sorted(settings.allowed_models_for(selected_provider))
        model_override: str | None
        if settings.allow_arbitrary_models or not allowed_models:
            default_model = settings.get_provider_model(selected_provider)
            model_override = st.text_input("Model Name", value=default_model).strip() or None
        else:
            model_override = st.selectbox("Model Name (server allowlist)", options=allowed_models)
        api_key_override: str | None = None
        if settings.allow_byok and PROVIDER_ALLOWLIST[selected_provider].requires_api_key:
            key_val = st.text_input(
                "API Key (local session only, never stored or logged)",
                type="password",
                key="kr_byok_input",
            )
            api_key_override = key_val.strip() or None
        allow_web = st.checkbox("Allow Web Verification for temporal queries", value=True)

    # Top telemetry ribbon backed by persistent SQLite session data.
    session_rec, session_turns = container.session_service.get_history(principal, session_id)
    total_tokens_known = [
        t.token_usage.total_tokens for t in session_turns if t.token_usage.total_tokens is not None
    ]
    tokens_display = f"{sum(total_tokens_known):,}" if total_tokens_known else "unavailable"
    last_ver = (
        session_turns[-1].verification_status.value
        if session_turns
        else VerificationStatus.NOT_VERIFIED.value
    )

    c1, c2, c3, c4, c5 = st.columns([2, 1, 2, 2, 1.5])
    c1.metric("Session", session_id[:12])
    c2.metric("Turns", session_rec.turn_count)
    c3.metric("Tokens (provider-reported)", tokens_display)
    c4.metric("Last Verification", last_ver)
    with c5:
        if st.button("Reset Session", use_container_width=True):
            container.session_service.delete_session(principal, session_id)
            new_sess = container.session_service.get_or_create(principal)
            st.session_state["kr_session_id"] = new_sess.session_id
            st.session_state["kr_messages"] = []
            st.rerun()
        if session_turns:
            export_json = json.dumps(
                [t.model_dump(mode="json") for t in session_turns],
                indent=2,
            )
            st.download_button(
                "Export JSON",
                data=export_json,
                file_name=f"knowledge_radar_{session_id}.json",
                mime="application/json",
                use_container_width=True,
            )

    st.divider()

    for turn in session_turns:
        with st.chat_message("user"):
            st.markdown(sanitize_markdown(turn.original_query))
        with st.chat_message("assistant"):
            tok_label = (
                f"{turn.token_usage.total_tokens:,} tok"
                if turn.token_usage.total_tokens is not None
                else "tokens: unavailable"
            )
            st.caption(
                f"status={turn.status.value} | verification={turn.verification_status.value} | "
                f"provider={turn.provider.value if turn.provider else 'none'} "
                f"({turn.model or 'n/a'}) | {tok_label} | {turn.latencies_ms.total:.1f} ms"
            )
            if turn.status == QueryStatus.PARTIAL_TRUNCATED:
                st.warning("Output was truncated by provider max-token limit.")
            st.markdown(sanitize_markdown(turn.answer))
            if turn.citations:
                with st.expander(f"Citations ({len(turn.citations)})"):
                    for cit in turn.citations:
                        prefix = "VALID" if cit.valid else "INVALID"
                        parts = [f"[{cit.evidence_id}] {prefix}"]
                        if cit.source_label:
                            parts.append(escape_label(cit.source_label))
                        if cit.original_filename:
                            parts.append(f"file={escape_label(cit.original_filename)}")
                        if cit.page_number is not None:
                            parts.append(f"p.{cit.page_number}")
                        if cit.section_path:
                            parts.append(escape_label(" > ".join(cit.section_path)))
                        if cit.table_id:
                            parts.append(f"table={escape_label(cit.table_id)}")
                        if cit.figure_id:
                            parts.append(f"figure={escape_label(cit.figure_id)}")
                        if cit.bbox is not None:
                            bx = ",".join(f"{v:.1f}" for v in cit.bbox)
                            parts.append(f"bbox=[{bx}]")
                        if cit.start_time_seconds is not None:
                            parts.append(f"t={cit.start_time_seconds:.1f}s")
                        safe_url = sanitize_url(cit.canonical_url)
                        if safe_url:
                            parts.append(safe_url)
                        if cit.published_at:
                            parts.append(f"published={escape_label(cit.published_at)}")
                        elif cit.modified_at:
                            parts.append(f"modified={escape_label(cit.modified_at)}")
                        if cit.offset_quality == "approximate":
                            parts.append("offset=approx")
                        if cit.reason:
                            parts.append(escape_label(cit.reason))
                        st.write(" | ".join(parts))

    prompt = st.chat_input("Ask a question grounded in your indexed sources...")
    if prompt:
        with st.spinner("Retrieving evidence and running query pipeline..."):
            try:
                result = asyncio.run(
                    container.query_service.answer(
                        principal,
                        prompt,
                        session_id=session_id,
                        provider=selected_provider,
                        model_override=model_override,
                        api_key_override=api_key_override,
                        allow_web_search=allow_web,
                    )
                )
                for warning_text in result.warnings:
                    st.warning(escape_label(warning_text))
                st.rerun()
            except KnowledgeRadarError as exc:
                st.error(escape_label(exc.message))


if __name__ == "__main__":
    main()
