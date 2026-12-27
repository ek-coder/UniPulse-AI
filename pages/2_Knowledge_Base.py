"""Page 2: Knowledge Base — Clean PDF upload, status monitoring, and page inspection."""

import hashlib
import streamlit as st

from core.config import DOCUMENTS_DIR
from core.database import Database
from core.rag_pipeline import ingest_pdf, seed_sample_documents


def _get_db() -> Database:
    if "unipulse_db" not in st.session_state:
        db = Database()
        seed_sample_documents(db)
        st.session_state["unipulse_db"] = db
    return st.session_state["unipulse_db"]


def _status_badge(status: str) -> str:
    if status == "indexed":
        return '<span class="up-pill up-pill-success"><span class="up-dot up-dot-success"></span>Indexed</span>'
    if status == "processing":
        return '<span class="up-pill up-pill-indigo"><span class="up-dot up-dot-indigo"></span>Processing</span>'
    return '<span class="up-pill up-pill-warning"><span class="up-dot up-dot-warning"></span>Failed</span>'


def main() -> None:
    db = _get_db()
    docs = db.list_documents()
    indexed_count = sum(1 for d in docs if d.status == "indexed")
    total_pages = sum(d.page_count for d in docs if d.status == "indexed")

    st.markdown(
        f"""
        <div class="up-page-header">
            <div>
                <h1 class="up-page-title">Knowledge Base</h1>
                <div class="up-page-subtitle">Upload university handbooks, regulations, and circulars for AI search</div>
            </div>
            <div><span class="up-pill up-pill-success">{indexed_count} indexed · {total_pages} pages</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("#### Upload a university PDF")
        st.caption(
            "Files are extracted and indexed automatically on upload. "
            "Scanned PDFs without extractable text show a warning instead of creating an empty index."
        )
        uploaded_files = st.file_uploader(
            "Drop PDF files here",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files:
            seen = st.session_state.setdefault("processed_upload_hashes", set())
            newly_processed = False
            for up in uploaded_files:
                raw = up.getvalue()
                digest = hashlib.sha256(raw).hexdigest() + "::" + up.name
                if digest in seen:
                    continue
                with st.spinner(f"Extracting and indexing {up.name}…"):
                    record = ingest_pdf(
                        db=db,
                        source=raw,
                        filename=up.name,
                        is_sample=False,
                    )
                seen.add(digest)
                newly_processed = True
                if record.status == "indexed":
                    st.success(
                        f"Indexed **{record.filename}** ({record.page_count} pages, {record.chunk_count} passages)."
                    )
                    if record.error_message:
                        st.warning(record.error_message)
                else:
                    st.error(f"**{record.filename}** could not be indexed: {record.error_message}")
            if newly_processed:
                st.rerun()

    docs = db.list_documents()
    s1, s2 = st.columns([3, 1], vertical_alignment="center")
    with s1:
        search_query = st.text_input(
            "Search knowledge base",
            placeholder="🔍  Filter documents by title or status…",
            label_visibility="collapsed",
        ).strip().lower()
    with s2:
        if not docs and DOCUMENTS_DIR.exists() and list(DOCUMENTS_DIR.glob("*.pdf")):
            if st.button("Restore sample PDFs", width="stretch"):
                seed_sample_documents(db)
                st.rerun()

    filtered = (
        [d for d in docs if search_query in d.filename.lower() or search_query in d.status.lower()]
        if search_query
        else docs
    )

    if not filtered:
        st.markdown(
            """
            <div class="up-empty-state">
                <h3 style="margin-top:0;color:#0F172A;">No matching documents</h3>
                <p>Upload a searchable university PDF above or clear your search filter.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for doc in filtered:
        with st.container(border=True):
            col_info, col_status, col_action = st.columns([3.6, 1.0, 0.85], vertical_alignment="center")
            with col_info:
                origin = "Sample library" if doc.is_sample else "Uploaded PDF"
                st.markdown(f"**📄 {doc.filename}**")
                st.caption(f"{doc.page_count} pages · {doc.chunk_count} passages · {origin}")
                if doc.status == "failed" and doc.error_message:
                    st.warning(doc.error_message)
                elif doc.error_message:
                    st.info(doc.error_message)
            with col_status:
                st.markdown(_status_badge(doc.status), unsafe_allow_html=True)
            with col_action:
                if st.button("Remove", key=f"del_doc_{doc.id}", width="stretch"):
                    db.delete_document(doc.id)
                    st.rerun()

            if doc.status == "indexed" and doc.page_count > 0:
                with st.expander(f"Preview extracted pages ({doc.page_count} pp.)", expanded=False):
                    page_num = st.number_input(
                        "Page number",
                        min_value=1,
                        max_value=doc.page_count,
                        value=1,
                        step=1,
                        key=f"inspect_page_{doc.id}",
                    )
                    page_text = db.get_page_text(doc.id, int(page_num)) or "(Empty page)"
                    st.text_area(
                        f"{doc.filename} — Page {page_num}",
                        value=page_text,
                        height=170,
                        disabled=True,
                        key=f"inspect_txt_{doc.id}_{page_num}",
                    )


main()
