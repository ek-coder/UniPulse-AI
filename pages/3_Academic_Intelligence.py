"""Page 3: Academic Intelligence — Student performance, distributions, CSV import, and support tiers."""

import plotly.express as px
import streamlit as st

from analytics.risk_model import MODEL_LIMITATIONS, SUPPORT_DISCLAIMER, classify_support_tiers
from analytics.student_data import (
    StudentDataError,
    compute_attendance_distribution,
    compute_department_breakdown,
    get_active_students_df,
    reset_to_sample_students,
    save_custom_students_csv,
)
from core.config import DEFAULT_BASELINE_ATTENDANCE


def main() -> None:
    df, is_custom, source_name = get_active_students_df()

    h1, h2 = st.columns([3.2, 1.1], vertical_alignment="center")
    with h1:
        st.markdown(
            f"""
            <div style="margin-bottom:0.5rem;">
                <h1 class="up-page-title">Academic intelligence</h1>
                <div class="up-page-subtitle">Student support indicators and attendance patterns · Dataset: <strong>{source_name}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        with st.popover("📤 Import Student CSV", width="stretch"):
            st.caption(
                "Required: `student_id`, `department`, `attendance_pct`. "
                "Optional: `semester`, `total_marks`, `assignments_submitted_pct`."
            )
            uploaded_csv = st.file_uploader("Upload student CSV", type=["csv"], label_visibility="collapsed")
            if uploaded_csv is not None and st.button("Apply uploaded CSV", type="primary", width="stretch"):
                try:
                    loaded = save_custom_students_csv(uploaded_csv.getvalue())
                    st.success(f"Loaded {len(loaded):,} records.")
                    st.rerun()
                except StudentDataError as exc:
                    st.error(str(exc))
            if is_custom and st.button("Reset to sample dataset", width="stretch"):
                reset_to_sample_students()
                st.rerun()

    st.divider()

    if df.empty:
        st.markdown(
            """
            <div class="up-empty-state">
                <h3 style="margin-top:0;color:#0F172A;">No student dataset loaded</h3>
                <p>Click <strong>📤 Import Student CSV</strong> above to upload compatible university records.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Compact inline filter bar
    fcol1, fcol2 = st.columns([1.8, 1.2], gap="medium")
    departments = sorted(df["department"].dropna().unique().tolist())
    with fcol1:
        selected_depts = st.multiselect(
            "Departments",
            options=departments,
            default=departments,
        )
    with fcol2:
        if "semester" in df.columns and df["semester"].notna().any():
            sems = sorted(df["semester"].dropna().astype(int).unique().tolist())
            selected_sems = st.multiselect("Semesters", options=sems, default=sems)
        else:
            selected_sems = None

    filtered = df[df["department"].isin(selected_depts)] if selected_depts else df.iloc[0:0]
    if selected_sems is not None and not filtered.empty:
        filtered = filtered[filtered["semester"].isin(selected_sems)]

    if filtered.empty:
        st.info("No students match the selected department or semester filters.")
        return

    support_res = classify_support_tiers(filtered)
    scored_df = support_res.df_with_tiers

    avg_att = float(scored_df["attendance_pct"].mean())
    below_75 = int((scored_df["attendance_pct"] < DEFAULT_BASELINE_ATTENDANCE).sum())
    high_support = support_res.tier_counts.get("High", 0)
    avg_marks = (
        float(scored_df["total_marks"].mean())
        if "total_marks" in scored_df.columns and scored_df["total_marks"].notna().any()
        else None
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="up-kpi-card">
                <div class="up-kpi-top"><span class="up-kpi-label">Students</span><span class="up-kpi-icon slate">🎓</span></div>
                <div class="up-kpi-value">{len(scored_df):,}</div>
                <div class="up-kpi-sub">Across {scored_df['department'].nunique()} department(s)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="up-kpi-card">
                <div class="up-kpi-top"><span class="up-kpi-label">Avg. attendance</span><span class="up-kpi-icon success">📊</span></div>
                <div class="up-kpi-value">{avg_att:.1f}%</div>
                <div class="up-kpi-sub">Baseline threshold: {int(DEFAULT_BASELINE_ATTENDANCE)}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="up-kpi-card">
                <div class="up-kpi-top"><span class="up-kpi-label">Below 75%</span><span class="up-kpi-icon warning">⏱</span></div>
                <div class="up-kpi-value warning">{below_75:,}</div>
                <div class="up-kpi-sub">{(below_75 / len(scored_df)) * 100:.1f}% of selection</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        marks_str = f"{avg_marks:.1f}" if avg_marks is not None else "N/A"
        st.markdown(
            f"""
            <div class="up-kpi-card">
                <div class="up-kpi-top"><span class="up-kpi-label">High support tier</span><span class="up-kpi-icon indigo">🩺</span></div>
                <div class="up-kpi-value indigo">{high_support:,}</div>
                <div class="up-kpi-sub">Avg marks: {marks_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns([1.1, 1.0], gap="large")
    with c_left:
        with st.container(border=True):
            st.subheader("Attendance distribution")
            dist_df = compute_attendance_distribution(scored_df)
            fig = px.bar(
                dist_df,
                x="Bucket",
                y="Students",
                text="Students",
                color="Bucket",
                color_discrete_map={
                    "Below 60%": "#DC2626",
                    "60–74%": "#F59E0B",
                    "75–84%": "#4F46E5",
                    "85–94%": "#4338CA",
                    "95–100%": "#16A34A",
                },
            )
            fig.update_layout(
                showlegend=False,
                height=290,
                margin=dict(l=10, r=10, t=10, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis_title="",
                yaxis_title="Students",
            )
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with c_right:
        with st.container(border=True):
            st.subheader("Marks & performance distribution")
            if "total_marks" in scored_df.columns and scored_df["total_marks"].notna().any():
                fig_m = px.histogram(
                    scored_df,
                    x="total_marks",
                    nbins=15,
                    color_discrete_sequence=["#4F46E5"],
                )
                fig_m.update_layout(
                    height=290,
                    margin=dict(l=10, r=10, t=10, b=10),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Total marks",
                    yaxis_title="Students",
                )
                st.plotly_chart(fig_m, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Uploaded CSV does not include marks columns (`total_marks` or `internal_marks` + `external_marks`).")

    tab_dept, tab_review, tab_model = st.tabs(
        ["📊 Department Breakdown", "🩺 Support Review Table", "ℹ️ Model Transparency"]
    )

    with tab_dept:
        with st.container(border=True):
            dept_table = compute_department_breakdown(scored_df, baseline_threshold=DEFAULT_BASELINE_ATTENDANCE)
            st.dataframe(dept_table, width="stretch", hide_index=True)

    with tab_review:
        with st.container(border=True):
            st.info(SUPPORT_DISCLAIMER)
            tier_filter = st.multiselect(
                "Filter support tiers",
                options=["High", "Medium", "Low"],
                default=["High", "Medium"],
            )
            review_view = scored_df[scored_df["support_tier"].isin(tier_filter)].sort_values(
                "support_score", ascending=False
            )
            display_cols = [
                c
                for c in (
                    "student_id",
                    "department",
                    "semester",
                    "attendance_pct",
                    "total_marks",
                    "assignments_submitted_pct",
                    "support_score",
                    "support_tier",
                )
                if c in review_view.columns
            ]
            st.dataframe(review_view[display_cols].head(200), width="stretch", hide_index=True)

    with tab_model:
        with st.container(border=True):
            st.write(f"**Method:** {support_res.model_used}")
            if support_res.feature_weights:
                st.write("**Fitted standardized feature weights:**", support_res.feature_weights)
            st.markdown("**Documented limitations:**")
            for item in MODEL_LIMITATIONS:
                st.markdown(f"- {item}")


main()
