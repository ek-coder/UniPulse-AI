"""Page 1: AI Assistant — Clean, focused chat workspace with verified page citations."""

from typing import Dict, List
import streamlit as st

from core.config import resolve_runtime_config
from core.database import Database
from core.llm import OllamaClient, OllamaError
from core.rag_pipeline import answer_question, seed_sample_documents


def _get_db() -> Database:
    if "unipulse_db" not in st.session_state:
        db = Database()
        seed_sample_documents(db)
        st.session_state["unipulse_db"] = db
    return st.session_state["unipulse_db"]


def _ensure_active_conversation(db: Database) -> int:
    conversations = db.list_conversations()
    active_id = st.session_state.get("active_conversation_id")
    if active_id and any(c.id == active_id for c in conversations):
        return int(active_id)
    if conversations:
        st.session_state["active_conversation_id"] = conversations[0].id
        return conversations[0].id
    new_id = db.create_conversation("New conversation")
    st.session_state["active_conversation_id"] = new_id
    return new_id


def _render_citations(db: Database, citations: List[Dict], msg_key: str) -> None:
    if not citations:
        return
    for idx, cit in enumerate(citations):
        doc_name = cit.get("doc_name", "Document")
        page_num = cit.get("page_number", 1)
        doc_id = cit.get("doc_id")
        score = cit.get("score", 0.0)
        passage = cit.get("passage_text", "")

        st.markdown(
            f"""
            <div class="up-citation-card">
                <div class="up-citation-title">📄 [{cit.get('index', idx + 1)}] {doc_name} · Page {page_num}</div>
                <div class="up-citation-meta">BM25 relevance score: {score}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"View source passage (Page {page_num})", expanded=False):
            st.write(passage)
            if doc_id is not None:
                if st.checkbox(
                    f"Show full page {page_num} text",
                    key=f"full_page_{msg_key}_{idx}_{doc_id}_{page_num}",
                ):
                    full_page = db.get_page_text(int(doc_id), int(page_num))
                    if full_page:
                        st.text_area(
                            f"{doc_name} — Page {page_num}",
                            value=full_page,
                            height=220,
                            disabled=True,
                            key=f"full_text_{msg_key}_{idx}_{doc_id}_{page_num}",
                        )


def main() -> None:
    db = _get_db()
    custom_ollama_url = st.session_state.get("custom_ollama_url", "").strip()
    rag_cfg = resolve_runtime_config(custom_ollama_url=custom_ollama_url)
    model_status = OllamaClient(rag_cfg).check_status(timeout=1.5)
    indexed_docs = db.list_documents(status="indexed")

    if model_status.ollama_online and model_status.model_available:
        badge = (
            '<span class="up-pill up-pill-success"><span class="up-dot up-dot-success"></span>'
            f'Local AI · {model_status.model_name}</span>'
        )
    elif model_status.provider == "cloud" and model_status.cloud_ready:
        badge = (
            '<span class="up-pill up-pill-success"><span class="up-dot up-dot-success"></span>'
            f'Cloud fallback · {model_status.model_name}</span>'
        )
    else:
        badge = (
            '<span class="up-pill up-pill-warning"><span class="up-dot up-dot-warning"></span>'
            'Fallback mode (Ollama offline · non-LLM)</span>'
        )

    st.markdown(
        f"""
        <div class="up-page-header">
            <div>
                <h1 class="up-page-title">AI Assistant</h1>
                <div class="up-page-subtitle">Ask policy questions backed by local Qwen2.5-3B and exact page citations</div>
            </div>
            <div>{badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not indexed_docs:
        st.markdown(
            """
            <div class="up-empty-state">
                <h3 style="margin-top:0;color:#0F172A;">No indexed documents yet</h3>
                <p>Upload at least one searchable PDF in the Knowledge Base to start asking questions.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Go to Knowledge Base →", type="primary"):
            st.switch_page("pages/2_Knowledge_Base.py")
        return

    if not (model_status.ollama_online and model_status.model_available) and not model_status.cloud_ready:
        st.warning(
            "**Local Ollama (`qwen2.5:3b`) is offline — running in non-LLM Verified Passage Fallback mode.** "
            "Answers below extract verified passages directly without generative synthesis. "
            "Start Ollama locally (`ollama serve`) for full Qwen2.5-3B generation."
        )

    # Compact single-row toolbar instead of multi-layer forms
    active_conv_id = _ensure_active_conversation(db)
    conversations = db.list_conversations()
    doc_options = {f"{d.filename} ({d.page_count} pp.)": d.id for d in indexed_docs}

    if "selected_doc_labels" not in st.session_state:
        st.session_state["selected_doc_labels"] = list(doc_options.keys())
    valid_defaults = [lbl for lbl in st.session_state["selected_doc_labels"] if lbl in doc_options]
    if not valid_defaults:
        valid_defaults = list(doc_options.keys())

    bar1, bar2, bar3, bar4 = st.columns([1.4, 1.7, 0.85, 0.65], gap="small")
    with bar1:
        with st.popover(f"📄 Sources ({len(valid_defaults)}/{len(doc_options)})", width="stretch"):
            picked_labels = st.multiselect(
                "Documents to search",
                options=list(doc_options.keys()),
                default=valid_defaults,
            )
            st.session_state["selected_doc_labels"] = picked_labels
    selected_doc_ids = [doc_options[lbl] for lbl in st.session_state["selected_doc_labels"] if lbl in doc_options]

    with bar2:
        conv_map = {f"{c.title} (#{c.id})": c.id for c in conversations}
        conv_labels = list(conv_map.keys())
        current_idx = next(
            (i for i, lbl in enumerate(conv_labels) if conv_map[lbl] == active_conv_id),
            0,
        )
        picked_conv_label = st.selectbox(
            "Conversation",
            options=conv_labels,
            index=current_idx,
            label_visibility="collapsed",
        )
        if conv_map[picked_conv_label] != active_conv_id:
            st.session_state["active_conversation_id"] = conv_map[picked_conv_label]
            st.rerun()

    with bar3:
        if st.button("＋ New chat", width="stretch"):
            new_id = db.create_conversation("New conversation")
            st.session_state["active_conversation_id"] = new_id
            st.rerun()

    with bar4:
        with st.popover("⚙", width="stretch"):
            st.caption("Local Ollama endpoint")
            url_val = st.text_input(
                "Ollama URL",
                value=custom_ollama_url or rag_cfg.ollama_base_url,
                help="Default: http://localhost:11434",
            )
            if url_val.strip() != (custom_ollama_url or rag_cfg.ollama_base_url):
                st.session_state["custom_ollama_url"] = url_val.strip()
                st.rerun()

    messages = db.get_messages(active_conv_id)

    # Starter prompt chips on an empty conversation
    clicked_starter = None
    if not messages:
        with st.container(border=True):
            st.markdown("#### Ask anything about your university policies")
            st.caption(
                "Every answer cites its source PDF and page number. Questions without supporting evidence are refused honestly."
            )
            s1, s2 = st.columns(2, gap="small")
            starters = [
                "Minimum attendance for End Semester Exams?",
                "Medical certificate 5-day submission rule?",
                "Maximum credit limit per semester?",
                "Pass criteria for Theory and Project Work?",
            ]
            for idx, q_text in enumerate(starters):
                col = s1 if idx % 2 == 0 else s2
                with col:
                    if st.button(f"💬  {q_text}", key=f"starter_{idx}", width="stretch"):
                        clicked_starter = q_text

    for msg in messages:
        with st.chat_message(msg.role):
            st.write(msg.content)
            if msg.role == "assistant":
                if not msg.grounded and msg.citations == []:
                    st.caption("No verified supporting passage found in the selected documents.")
                _render_citations(db, msg.citations, msg_key=f"hist_{msg.id}")

    prefill = st.session_state.pop("prefill_question", None)
    user_prompt = st.chat_input("Ask a question about your documents…")
    question = clicked_starter or prefill or user_prompt

    if question:
        if not selected_doc_ids:
            st.warning("Select at least one document under **📄 Sources** before asking a question.")
            return

        with st.chat_message("user"):
            st.write(question)

        db.add_message(active_conv_id, "user", question)
        if len(messages) == 0:
            short_title = (question[:42] + "…") if len(question) > 42 else question
            db.update_conversation_title(active_conv_id, short_title)

        history_for_llm = [{"role": m.role, "content": m.content} for m in messages]

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and verifying citations…"):
                try:
                    rag_resp = answer_question(
                        question=question,
                        db=db,
                        doc_ids=selected_doc_ids,
                        config=rag_cfg,
                        chat_history=history_for_llm,
                        allow_cloud_fallback=True,
                        allow_extractive_fallback=True,
                    )
                except OllamaError as exc:
                    err_text = (
                        f"Local AI runtime unavailable: {exc}\n\n"
                        "Verify Ollama is running (`ollama serve`) with `qwen2.5:3b` pulled."
                    )
                    st.error(err_text)
                    db.add_message(active_conv_id, "assistant", err_text, citations=[], grounded=False)
                    return

            st.write(rag_resp.answer)
            cit_dicts = [c.to_dict() for c in rag_resp.citations]
            if rag_resp.refusal:
                st.caption("Honest refusal: supporting evidence was missing or insufficient.")
            else:
                if rag_resp.mode == "ollama":
                    mode_lbl = f"{rag_cfg.model_name} (Local Ollama)"
                elif rag_resp.mode == "cloud":
                    mode_lbl = f"{rag_cfg.cloud_model_name} (Cloud fallback)"
                else:
                    mode_lbl = "Non-LLM passage fallback (Ollama offline)"
                st.caption(
                    f"Answered in {rag_resp.latency_ms / 1000.0:.2f}s · "
                    f"{len(cit_dicts)} verified source passage(s) · {mode_lbl}"
                )
            _render_citations(db, cit_dicts, msg_key=f"live_{len(messages) + 1}")
            db.add_message(
                active_conv_id,
                "assistant",
                rag_resp.answer,
                citations=cit_dicts,
                grounded=rag_resp.grounded,
            )


main()
