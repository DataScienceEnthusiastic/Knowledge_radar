"""Thin Streamlit UI calling Knowledge Radar's shared service layer directly."""

from __future__ import annotations

import asyncio
import json

import streamlit as st

from knowledge_radar.config import PROVIDER_ALLOWLIST, get_settings
from knowledge_radar.container import AppContainer, build_container
from knowledge_radar.domain.enums import AuthMode, QueryStatus, VerificationStatus
from knowledge_radar.domain.models import Principal
from knowledge_radar.errors import KnowledgeRadarError
from knowledge_radar.ingestion.service import IngestionRequest
from knowledge_radar.ui.sanitization import escape_label, sanitize_markdown, sanitize_url


@st.cache_resource
def _get_shared_container() -> AppContainer:
    settings = get_settings()
    return build_container(settings)


def _resolve_ui_principal(container: AppContainer) -> Principal | None:
    if container.settings.auth_mode == AuthMode.LOCAL:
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

    principal = _resolve_ui_principal(container)
    if principal is None:
        return

    if "kr_session_id" not in st.session_state:
        sess = container.session_service.get_or_create(principal)
        st.session_state["kr_session_id"] = sess.session_id
    if "kr_messages" not in st.session_state:
        st.session_state["kr_messages"] = []

    with st.sidebar:
        st.header("Document Vault")
        st.caption(
            "Capabilities: PDF text/tables/OCR (when Tesseract is installed), "
            "image OCR (no vision model unless configured), static HTML webpages "
            "(no JS execution), YouTube captions (no audio transcription)."
        )
        uploaded_files = st.file_uploader(
            "Upload PDF, Image, TXT, or Markdown",
            type=["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff", "txt", "md"],
            accept_multiple_files=True,
        )
        urls_raw = st.text_area(
            "Webpage or YouTube URLs (one per line)",
            placeholder="https://example.com/article\nhttps://www.youtube.com/watch?v=...",
            height=90,
        )
        if st.button("Ingest Sources", type="primary", use_container_width=True):
            for upload in uploaded_files or []:
                raw = upload.getvalue()
                try:
                    job = container.indexing_service.ingest_sync(
                        principal,
                        IngestionRequest(filename=upload.name, file_bytes=raw),
                    )
                    if job.deduplicated:
                        st.info(f"Deduplicated '{escape_label(upload.name)}' (already indexed).")
                    else:
                        st.success(
                            f"Indexed '{escape_label(upload.name)}' ({job.chunk_count} chunks)."
                        )
                    for warn in job.warnings:
                        st.warning(f"{warn.code}: {warn.message}")
                except KnowledgeRadarError as exc:
                    st.error(f"{upload.name}: {exc.message}")

            for raw_line in urls_raw.splitlines():
                url = raw_line.strip()
                if not url:
                    continue
                try:
                    job = container.indexing_service.ingest_sync(
                        principal,
                        IngestionRequest(url=url),
                    )
                    st.success(f"Indexed {escape_label(url)} ({job.chunk_count} chunks).")
                    for warn in job.warnings:
                        st.warning(f"{warn.code}: {warn.message}")
                except KnowledgeRadarError as exc:
                    st.error(f"{escape_label(url)}: {exc.message}")

        st.divider()
        st.subheader("Indexed Documents")
        docs = container.indexing_service.list_documents(principal)
        if not docs:
            st.caption("No documents indexed for this tenant.")
        for doc in docs:
            label = escape_label(
                doc.title or doc.original_filename or doc.canonical_url or doc.document_id
            )
            col_a, col_b = st.columns([4, 1])
            with col_a:
                st.write(f"{label} (v{doc.version_number}, {doc.chunk_count} chunks)")
            with col_b:
                if st.button("Del", key=f"del_{doc.document_id}"):
                    container.indexing_service.delete_document(principal, doc.document_id)
                    st.rerun()

        st.divider()
        st.header("Provider Settings")
        provider_options = list(PROVIDER_ALLOWLIST.keys())
        selected_provider = st.selectbox(
            "Provider (fixed server allowlist)",
            options=provider_options,
            format_func=lambda p: PROVIDER_ALLOWLIST[p].display_name,
        )
        default_model = settings.get_provider_model(selected_provider)
        model_override = st.text_input("Model Name", value=default_model).strip() or None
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
    session_id: str = st.session_state["kr_session_id"]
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
                        if cit.page_number is not None:
                            parts.append(f"p.{cit.page_number}")
                        if cit.section_path:
                            parts.append(escape_label(" > ".join(cit.section_path)))
                        if cit.table_id:
                            parts.append(f"table={cit.table_id}")
                        if cit.start_time_seconds is not None:
                            parts.append(f"t={cit.start_time_seconds:.1f}s")
                        safe_url = sanitize_url(cit.canonical_url)
                        if safe_url:
                            parts.append(safe_url)
                        if cit.reason:
                            parts.append(cit.reason)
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
                for warn in result.warnings:
                    st.warning(warn)
                st.rerun()
            except KnowledgeRadarError as exc:
                st.error(exc.message)


if __name__ == "__main__":
    main()
