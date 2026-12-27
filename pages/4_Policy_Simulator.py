"""Page 4: Policy Simulator — Interactive attendance threshold impact modeling."""

import plotly.graph_objects as go
import streamlit as st

from analytics.simulator import SIMULATOR_DISCLAIMER, simulate_attendance_policy
from analytics.student_data import get_active_students_df
from core.config import DEFAULT_BASELINE_ATTENDANCE


def main() -> None:
    st.markdown(
        """
        <div class="up-page-header">
            <div>
                <h1 class="up-page-title">Attendance policy simulator</h1>
                <div class="up-page-subtitle">Test how a proposed attendance threshold affects current student records</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df, _, source_name = get_active_students_df()
    if df.empty:
        st.markdown(
            """
            <div class="up-empty-state">
                <h3 style="margin-top:0;color:#0F172A;">No student records available</h3>
                <p>Import a compatible student CSV in Analytics before running policy simulations.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if "sim_proposed_pct" not in st.session_state:
        st.session_state["sim_proposed_pct"] = 85

    with st.container(border=True):
        st.caption("Quick policy presets")
        p1, p2, p3, p4 = st.columns(4, gap="small")
        presets = [
            ("70% Lenient", 70),
            ("75% Baseline", 75),
            ("80% Moderate", 80),
            ("85% Strict", 85),
        ]
        for col, (lbl, val) in zip((p1, p2, p3, p4), presets):
            with col:
                btn_type = "primary" if st.session_state["sim_proposed_pct"] == val else "secondary"
                if st.button(lbl, key=f"preset_{val}", type=btn_type, width="stretch"):
                    st.session_state["sim_proposed_pct"] = val
                    st.rerun()

        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        col_slider, col_base = st.columns([3.0, 1.0], gap="large")
        with col_slider:
            proposed = st.slider(
                "Proposed minimum attendance (%)",
                min_value=50,
                max_value=95,
                step=1,
                key="sim_proposed_pct",
            )
        with col_base:
            baseline = st.number_input(
                "Baseline policy (%)",
                min_value=50,
                max_value=90,
                value=int(DEFAULT_BASELINE_ATTENDANCE),
                step=1,
            )

        sim = simulate_attendance_policy(
            df=df,
            proposed_threshold=float(proposed),
            baseline_threshold=float(baseline),
        )

        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            st.markdown(
                f"""
                <div class="up-kpi-card">
                    <div class="up-kpi-top"><span class="up-kpi-label">At or above ({proposed}%)</span><span class="up-kpi-icon success">✓</span></div>
                    <div class="up-kpi-value success">{sim.at_or_above:,}</div>
                    <div class="up-kpi-sub">{(sim.at_or_above / sim.total_students) * 100:.1f}% of {sim.total_students:,} students</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="up-kpi-card">
                    <div class="up-kpi-top"><span class="up-kpi-label">Below ({proposed}%)</span><span class="up-kpi-icon warning">!</span></div>
                    <div class="up-kpi-value danger">{sim.below_threshold:,}</div>
                    <div class="up-kpi-sub">{(sim.below_threshold / sim.total_students) * 100:.1f}% of {sim.total_students:,} students</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        delta_sign = "+" if sim.delta_affected > 0 else ""
        delta_cls = "warning" if sim.delta_affected > 0 else "success"
        with m3:
            st.markdown(
                f"""
                <div class="up-kpi-card">
                    <div class="up-kpi-top"><span class="up-kpi-label">Net change vs {int(baseline)}%</span><span class="up-kpi-icon indigo">Δ</span></div>
                    <div class="up-kpi-value {delta_cls}">{delta_sign}{sim.delta_affected:,}</div>
                    <div class="up-kpi-sub">Baseline below {int(baseline)}%: {sim.baseline_below:,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        fail_pct = (sim.below_threshold / sim.total_students) * 100.0 if sim.total_students else 0.0
        pass_pct = 100.0 - fail_pct

        st.markdown(
            f"""
            <div class="up-split-bar">
                <div class="up-split-fail" style="width:{fail_pct:.2f}%;"></div>
                <div class="up-split-pass" style="width:{pass_pct:.2f}%;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"{SIMULATOR_DISCLAIMER} (Active dataset: {source_name})")

    left_col, right_col = st.columns([1.1, 1.0], gap="large")
    with left_col:
        with st.container(border=True):
            st.subheader("Impact by department")
            dept_df = sim.department_breakdown
            fig = go.Figure(
                data=[
                    go.Bar(
                        name=f"Baseline (<{int(baseline)}%)",
                        x=dept_df["Department"],
                        y=dept_df["Baseline below"],
                        marker_color="#94A3B8",
                    ),
                    go.Bar(
                        name=f"Proposed (<{proposed}%)",
                        x=dept_df["Department"],
                        y=dept_df["Proposed below"],
                        marker_color="#4F46E5",
                    ),
                ]
            )
            fig.update_layout(
                barmode="group",
                height=300,
                margin=dict(l=10, r=10, t=10, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                yaxis_title="Students below threshold",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with right_col:
        with st.container(border=True):
            st.subheader("Department impact table")
            st.dataframe(sim.department_breakdown, width="stretch", hide_index=True)

    with st.expander(
        f"Newly affected student records ({sim.newly_affected_count:,} students between {int(baseline)}% and {proposed}%)",
        expanded=False,
    ):
        if sim.newly_affected_students.empty:
            st.write("No additional students move below the threshold under this proposed setting.")
        else:
            st.dataframe(sim.newly_affected_students.head(200), width="stretch", hide_index=True)


main()
