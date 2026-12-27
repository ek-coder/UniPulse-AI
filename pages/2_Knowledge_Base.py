"""Page 2: Knowledge Base — Upload, inspect, search, and remove university PDF documents."""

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
        return '<span class="up-pill up-pill-success">Indexed</span>'
    if status == "processing":
        return '<span class="up-pill up-pill-indigo">Processing</span>'
    return '<span class="up-pill up-pill-warning">Failed</span>'


def main() -> None:
    db = _get_db()
    docs = db.list_documents()
    indexed_count = sum(1 for d in docs if d.status == "indexed")

    st.markdown(
        f"""
        <div class="up-page-header">
            <div>
                <h1 class="up-page-title">Knowledge Base</h1>
                <div class="up-page-subtitle">Manage the documents your assistant can search.</div>
            </div>
            <div><span class="up-pill up-pill-success">{indexed_count} indexed</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Upload a university PDF")
        st.caption(
            "Extract text, index pages, and make the document searchable. "
            "Scanned PDFs without extractable text will show a clear warning."
        )
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files:
            if st.button("Process & index uploaded PDFs", type="primary"):
                for up in uploaded_files:
                    with st.spinner(f"Processing {up.name}…"):
                        record = ingest_pdf(
                            db=db,
                            source=up.getvalue(),
                            filename=up.name,
                            is_sample=False,
                        )
                    if record.status == "indexed":
                        st.success(
                            f"Indexed **{record.filename}** ({record.page_count} pages, {record.chunk_count} passages)."
                        )
                        if record.error_message:
                            st.warning(record.error_message)
                    else:
                        st.error(f"**{record.filename}** failed to index: {record.error_message}")
                st.rerun()

    docs = db.list_documents()
    search_query = st.text_input(
        "Search knowledge base",
        placeholder="Filter documents by filename or status…",
    ).strip().lower()

    if search_query:
        filtered = [
            d for d in docs
            if search_query in d.filename.lower() or search_query in d.status.lower()
        ]
    else:
        filtered = docs

    if not filtered:
        st.markdown(
            """
            <div class="up-empty-state">
                <h3 style="margin-top:0;color:#0F172A;">No documents match your knowledge base view</h3>
                <p>Upload a university handbook, regulation PDF, or circular above to begin indexing.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not docs and DOCUMENTS_DIR.exists() and list(DOCUMENTS_DIR.glob("*.pdf")):
            if st.button("Restore sample university documents", type="secondary"):
                seed_sample_documents(db)
                st.rerun()
        return

    for doc in filtered:
        with st.container(border=True):
            col_info, col_status, col_action = st.columns([3.5, 1.0, 0.9], vertical_alignment="center")
            with col_info:
                tag = " · Sample dataset" if doc.is_sample else " · Uploaded"
                st.markdown(f"**{doc.filename}**")
                st.caption(f"{doc.page_count} pages · {doc.chunk_count} indexed passages · PDF{tag}")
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
                with st.expander(f"Inspect extracted pages · {doc.filename}", expanded=False):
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
                        f"Extracted text — Page {page_num}",
                        value=page_text,
                        height=180,
                        disabled=True,
                        key=f"inspect_txt_{doc.id}_{page_num}",
                    )


main()
