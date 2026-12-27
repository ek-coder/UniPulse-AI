"""Page 3: Academic Intelligence — Student performance, attendance distributions, CSV import, and support indicators."""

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
    st.markdown(
        """
        <div class="up-page-header">
            <div>
                <h1 class="up-page-title">Academic intelligence</h1>
                <div class="up-page-subtitle">Student support and performance</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Import compatible student CSV", expanded=False):
        st.caption(
            "Required columns: `student_id`, `department`, `attendance_pct`. "
            "Optional columns: `semester`, `internal_marks`, `external_marks`, `total_marks`, "
            "`credits_earned`, `assignments_submitted_pct`, `lms_engagement_score`."
        )
        uploaded_csv = st.file_uploader("Upload student CSV", type=["csv"], label_visibility="collapsed")
        c1, c2 = st.columns([1, 1])
        with c1:
            if uploaded_csv is not None and st.button("Load imported CSV", type="primary"):
                try:
                    loaded = save_custom_students_csv(uploaded_csv.getvalue())
                    st.success(f"Loaded {len(loaded):,} student records from {uploaded_csv.name}.")
                    st.rerun()
                except StudentDataError as exc:
                    st.error(str(exc))
        with c2:
            if st.button("Reset to sample dataset"):
                reset_to_sample_students()
                st.rerun()

    df, is_custom, source_name = get_active_students_df()
    if df.empty:
        st.markdown(
            """
            <div class="up-empty-state">
                <h3 style="margin-top:0;color:#0F172A;">No student dataset loaded</h3>
                <p>Import a compatible student CSV above to view attendance distributions, department breakdowns, and support indicators.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Filters
    fcol1, fcol2, fcol3 = st.columns([1.4, 1.0, 1.6])
    departments = sorted(df["department"].dropna().unique().tolist())
    with fcol1:
        selected_depts = st.multiselect(
            "Filter by department",
            options=departments,
            default=departments,
        )
    with fcol2:
        if "semester" in df.columns and df["semester"].notna().any():
            sems = sorted(df["semester"].dropna().astype(int).unique().tolist())
            selected_sems = st.multiselect("Semester", options=sems, default=sems)
        else:
            selected_sems = None
    with fcol3:
        st.caption(f"Active dataset: **{source_name}** ({'Custom import' if is_custom else 'Synthetic sample'})")

    filtered = df[df["department"].isin(selected_depts)] if selected_depts else df.iloc[0:0]
    if selected_sems is not None and not filtered.empty:
        filtered = filtered[filtered["semester"].isin(selected_sems)]

    if filtered.empty:
        st.info("No students match the selected department/semester filters.")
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
                <div class="up-kpi-label">Filtered students</div>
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
                <div class="up-kpi-label">Average attendance</div>
                <div class="up-kpi-value">{avg_att:.1f}%</div>
                <div class="up-kpi-sub">Baseline policy: {int(DEFAULT_BASELINE_ATTENDANCE)}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="up-kpi-card">
                <div class="up-kpi-label">Below 75% baseline</div>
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
                <div class="up-kpi-label">High support tier</div>
                <div class="up-kpi-value indigo">{high_support:,}</div>
                <div class="up-kpi-sub">Avg marks: {marks_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns([1.15, 1.0], gap="large")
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
                height=300,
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
                    height=300,
                    margin=dict(l=10, r=10, t=10, b=10),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Total marks",
                    yaxis_title="Students",
                )
                st.plotly_chart(fig_m, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Uploaded CSV does not include marks columns (`total_marks` or `internal_marks` + `external_marks`).")

    with st.container(border=True):
        st.subheader("Department breakdown")
        dept_table = compute_department_breakdown(scored_df, baseline_threshold=DEFAULT_BASELINE_ATTENDANCE)
        st.dataframe(dept_table, width="stretch", hide_index=True)

    with st.container(border=True):
        st.subheader("Academic support review table")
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

        with st.expander("Model transparency & documented limitations", expanded=False):
            st.write(f"**Method:** {support_res.model_used}")
            if support_res.feature_weights:
                st.write("**Fitted standardized feature weights:**", support_res.feature_weights)
            for item in MODEL_LIMITATIONS:
                st.markdown(f"- {item}")


main()
