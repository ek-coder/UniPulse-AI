"""UniPulse AI — Main Streamlit application entry point and University Overview dashboard."""

import base64

import plotly.express as px
import streamlit as st

from analytics.risk_model import classify_support_tiers
from analytics.student_data import compute_department_breakdown, get_active_students_df
from core.config import ASSETS_DIR, DEFAULT_BASELINE_ATTENDANCE, resolve_runtime_config
from core.database import Database
from core.llm import OllamaClient
from core.rag_pipeline import seed_sample_documents


st.set_page_config(
    page_title="UniPulse AI — University Intelligence Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _logo_data_uri() -> str:
    logo_path = ASSETS_DIR / "logo.svg"
    if not logo_path.exists():
        return ""
    encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def get_db() -> Database:
    if "unipulse_db" not in st.session_state:
        db = Database()
        seed_sample_documents(db)
        st.session_state["unipulse_db"] = db
    return st.session_state["unipulse_db"]


def _get_effective_ollama_status():
    custom_url = str(st.session_state.get("custom_ollama_url", "")).strip()
    cfg = resolve_runtime_config(custom_ollama_url=custom_url)
    return OllamaClient(cfg).check_status(timeout=1.5)


def render_sidebar_chrome(model_status) -> None:
    logo_path = ASSETS_DIR / "logo.svg"
    if logo_path.exists():
        st.logo(str(logo_path))

    logo_uri = _logo_data_uri()
    logo_img = (
        f'<img src="{logo_uri}" width="32" height="32" alt="UniPulse AI logo" />'
        if logo_uri
        else ""
    )

    if model_status.ollama_online and model_status.model_available:
        dot_color = "#16A34A"
        status_text = "Local AI online"
        sub_text = f"Ollama · {model_status.model_name}"
    elif model_status.provider == "cloud" and model_status.cloud_ready:
        dot_color = "#16A34A"
        status_text = "Cloud AI online"
        sub_text = f"Live AI · {model_status.model_name}"
    elif model_status.ollama_online:
        dot_color = "#F59E0B"
        status_text = "Model not pulled"
        sub_text = f"Run: ollama pull {model_status.model_name}"
    else:
        dot_color = "#F59E0B"
        status_text = "Ollama offline (Fallback)"
        sub_text = "Non-LLM passage fallback · run ollama serve"

    st.sidebar.markdown(
        f"""
        <div class="up-sidebar-status">
            <div style="display:flex;align-items:center;gap:10px;padding-bottom:8px;margin-bottom:8px;border-bottom:1px solid rgba(255,255,255,0.08);">
                {logo_img}
                <div>
                    <div style="font-size:0.95rem;font-weight:700;color:#FFFFFF;line-height:1.2;">UniPulse AI</div>
                    <div style="font-size:0.74rem;color:#94A3B8;">University intelligence</div>
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;font-weight:600;color:#F8FAFC;">
                <span style="width:8px;height:8px;border-radius:999px;background:{dot_color};display:inline-block;"></span>
                <span>{status_text}</span>
            </div>
            <div style="color:#94A3B8;margin-top:4px;font-size:0.74rem;">{sub_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview() -> None:
    db = get_db()
    model_status = _get_effective_ollama_status()
    students_df, _, source_name = get_active_students_df()
    indexed_docs = db.list_documents(status="indexed")

    if model_status.ollama_online and model_status.model_available:
        pill_html = (
            '<span class="up-pill up-pill-success">'
            '<span class="up-dot up-dot-success"></span>Local AI online (Qwen2.5-3B)</span>'
        )
    elif model_status.provider == "cloud" and model_status.cloud_ready:
        pill_html = (
            '<span class="up-pill up-pill-success">'
            '<span class="up-dot up-dot-success"></span>Cloud fallback online</span>'
        )
    elif model_status.ollama_online:
        pill_html = (
            '<span class="up-pill up-pill-warning">'
            '<span class="up-dot up-dot-warning"></span>Model missing</span>'
        )
    else:
        pill_html = (
            '<span class="up-pill up-pill-warning">'
            '<span class="up-dot up-dot-warning"></span>Fallback mode (Ollama offline)</span>'
        )

    st.markdown(
        f"""
        <div class="up-page-header">
            <div>
                <h1 class="up-page-title">University overview</h1>
                <div class="up-page-subtitle">Academic regulations, student support, and policy impact at a glance</div>
            </div>
            <div>{pill_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_students = len(students_df)
    doc_count = len(indexed_docs)
    avg_attendance = float(students_df["attendance_pct"].mean()) if not students_df.empty else 0.0

    support_res = classify_support_tiers(students_df)
    below_baseline = (
        int((students_df["attendance_pct"] < DEFAULT_BASELINE_ATTENDANCE).sum())
        if not students_df.empty
        else 0
    )
    support_review_count = (
        support_res.tier_counts.get("High", 0) + support_res.tier_counts.get("Medium", 0)
        if not students_df.empty
        else 0
    )

    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        st.markdown(
            f"""
            <div class="up-kpi-card">
                <div class="up-kpi-top">
                    <span class="up-kpi-label">Students</span>
                    <span class="up-kpi-icon slate">🎓</span>
                </div>
                <div class="up-kpi-value">{total_students:,}</div>
                <div class="up-kpi-sub">Dataset: {source_name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="up-kpi-card">
                <div class="up-kpi-top">
                    <span class="up-kpi-label">Documents</span>
                    <span class="up-kpi-icon indigo">📄</span>
                </div>
                <div class="up-kpi-value indigo">{doc_count}</div>
                <div class="up-kpi-sub">Indexed in knowledge base</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="up-kpi-card">
                <div class="up-kpi-top">
                    <span class="up-kpi-label">Avg. attendance</span>
                    <span class="up-kpi-icon success">📊</span>
                </div>
                <div class="up-kpi-value">{avg_attendance:.1f}%</div>
                <div class="up-kpi-sub">{below_baseline:,} below {int(DEFAULT_BASELINE_ATTENDANCE)}% baseline</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="up-kpi-card">
                <div class="up-kpi-top">
                    <span class="up-kpi-label">Support review</span>
                    <span class="up-kpi-icon warning">⚠️</span>
                </div>
                <div class="up-kpi-value warning">{support_review_count:,}</div>
                <div class="up-kpi-sub">{support_res.tier_counts.get('High', 0)} high · {support_res.tier_counts.get('Medium', 0)} medium</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("Academic support distribution")
            if students_df.empty:
                st.info("No student records loaded. Import a compatible CSV in Analytics.")
            else:
                tier_df = (
                    support_res.df_with_tiers["support_tier"]
                    .value_counts()
                    .reindex(["Low", "Medium", "High"], fill_value=0)
                    .reset_index()
                )
                tier_df.columns = ["Support tier", "Students"]
                fig = px.bar(
                    tier_df,
                    x="Support tier",
                    y="Students",
                    color="Support tier",
                    color_discrete_map={
                        "Low": "#4F46E5",
                        "Medium": "#F59E0B",
                        "High": "#DC2626",
                    },
                    text="Students",
                )
                fig.update_layout(
                    showlegend=False,
                    margin=dict(l=10, r=10, t=15, b=10),
                    height=265,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="",
                    yaxis_title="Students",
                )
                fig.update_traces(textposition="outside", marker_line_width=0)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption("Exploratory support indicators computed from local student records — not disciplinary decisions.")

    with right_col:
        with st.container(border=True):
            st.subheader("Ask UniPulse")
            st.caption("Ask any question across your indexed regulations and circulars.")

            quick_question = st.text_input(
                "Question",
                placeholder="e.g. What is the minimum attendance for End Semester Exams?",
                label_visibility="collapsed",
                key="overview_quick_question",
            )
            c_btn1, c_btn2 = st.columns(2, gap="small")
            with c_btn1:
                if st.button("Ask AI Assistant →", type="primary", width="stretch"):
                    if quick_question.strip():
                        st.session_state["prefill_question"] = quick_question.strip()
                    st.switch_page("pages/1_AI_Assistant.py")
            with c_btn2:
                if st.button("Simulate Policy →", width="stretch"):
                    st.switch_page("pages/4_Policy_Simulator.py")

            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            st.caption("Try a one-click question")
            for sample_q in (
                "What is the minimum attendance percentage mandated in each course?",
                "Within how many days must a medical certificate be submitted?",
                "What is the maximum credit limit per semester?",
            ):
                if st.button(f"💬  {sample_q}", key=f"sample_q_{hash(sample_q)}", width="stretch"):
                    st.session_state["prefill_question"] = sample_q
                    st.switch_page("pages/1_AI_Assistant.py")

    if not students_df.empty:
        st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            h1, h2 = st.columns([3, 1], vertical_alignment="center")
            with h1:
                st.subheader("Department attendance snapshot")
            with h2:
                if st.button("Open full Analytics →", width="stretch"):
                    st.switch_page("pages/3_Academic_Intelligence.py")
            dept_df = compute_department_breakdown(students_df, baseline_threshold=DEFAULT_BASELINE_ATTENDANCE)
            st.dataframe(dept_df, width="stretch", hide_index=True)


def main() -> None:
    _load_css()
    get_db()
    model_status = _get_effective_ollama_status()
    render_sidebar_chrome(model_status)

    pages = {
        "WORKSPACE": [
            st.Page(render_overview, title="Overview", icon=":material/dashboard:", default=True),
            st.Page("pages/1_AI_Assistant.py", title="AI Assistant", icon=":material/chat:"),
            st.Page("pages/2_Knowledge_Base.py", title="Knowledge Base", icon=":material/description:"),
        ],
        "ACADEMIC INTELLIGENCE": [
            st.Page("pages/3_Academic_Intelligence.py", title="Analytics", icon=":material/analytics:"),
            st.Page("pages/4_Policy_Simulator.py", title="Policy Simulator", icon=":material/tune:"),
        ],
        "STRATEGY": [
            st.Page("pages/5_University_Insights.py", title="University Insights", icon=":material/school:"),
        ],
    }

    nav = st.navigation(pages, position="sidebar")
    nav.run()


if __name__ == "__main__":
    main()
