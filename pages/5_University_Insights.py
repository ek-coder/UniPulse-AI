"""Page 5: University Insights — 25 private Indian universities readiness index with tabbed explorer."""

import plotly.graph_objects as go
import streamlit as st

from analytics.university_scoring import (
    SCORING_WEIGHTS,
    get_top_five_summary,
    load_universities_df,
)


def main() -> None:
    st.markdown(
        """
        <div class="up-page-header">
            <div>
                <h1 class="up-page-title">University readiness index</h1>
                <div class="up-page-subtitle">25 private Indian universities · Evidence-backed public-data methodology</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = load_universities_df()
    if df.empty:
        st.markdown(
            """
            <div class="up-empty-state">
                <h3 style="margin-top:0;color:#0F172A;">University scoring dataset not found</h3>
                <p>Ensure <code>data/universities.csv</code> is present in the workspace.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Top 3 Podium Strip
    top3 = df.head(3)
    p_cols = st.columns(3, gap="medium")
    medals = ["🥇 #1", "🥈 #2", "🥉 #3"]
    for idx, (_, row) in enumerate(top3.iterrows()):
        with p_cols[idx]:
            st.markdown(
                f"""
                <div class="up-podium-card">
                    <div style="font-size:0.78rem;font-weight:700;color:#4F46E5;">{medals[idx]} · {row['state']}</div>
                    <div style="font-size:1.05rem;font-weight:700;color:#0F172A;margin:4px 0;">{row['university_name']}</div>
                    <div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:6px;">
                        <span style="font-size:1.5rem;font-weight:700;color:#0F172A;">{row['readiness_score']:.1f}</span>
                        <span style="font-size:0.78rem;color:#64748B;">{row['evidence_completeness_pct']:.0f}% evidence</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    tab_board, tab_compare, tab_evidence, tab_weights = st.tabs(
        [
            "🏆 Leaderboard (25)",
            "⚖️ Side-by-Side Comparison",
            "🔍 Top 5 & Evidence Inspector",
            "📐 Scoring Weights",
        ]
    )

    with tab_board:
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.6, 1.4, 1.1], vertical_alignment="center")
            with f1:
                search_txt = st.text_input(
                    "Search university",
                    placeholder="🔍  Search university or city…",
                    label_visibility="collapsed",
                ).strip().lower()
            with f2:
                states = sorted(df["state"].dropna().unique().tolist())
                selected_states = st.multiselect(
                    "States",
                    options=states,
                    default=[],
                    placeholder="All states (filter optional)",
                    label_visibility="collapsed",
                )
            with f3:
                only_complete = st.checkbox("100% evidence only", value=False)

            view = df[df["state"].isin(selected_states)] if selected_states else df
            if search_txt:
                view = view[
                    view["university_name"].str.lower().str.contains(search_txt, na=False)
                    | view["city"].str.lower().str.contains(search_txt, na=False)
                ]
            if only_complete:
                view = view[~view["has_missing_evidence"]]

            display_df = view[
                [
                    "rank",
                    "university_name",
                    "state",
                    "official_website",
                    "nirf_2025_band",
                    "readiness_score",
                    "evidence_completeness_pct",
                    "missing_dimensions",
                    "date_checked",
                ]
            ].rename(
                columns={
                    "rank": "#",
                    "university_name": "University",
                    "state": "State",
                    "official_website": "Website",
                    "nirf_2025_band": "NIRF / Band",
                    "readiness_score": "Score",
                    "evidence_completeness_pct": "Evidence %",
                    "missing_dimensions": "Missing",
                    "date_checked": "Checked",
                }
            )
            st.dataframe(display_df, width="stretch", hide_index=True)

    with tab_compare:
        with st.container(border=True):
            uni_names = df["university_name"].tolist()
            picked = st.multiselect(
                "Select 2–4 universities to compare",
                options=uni_names,
                default=uni_names[:3],
                max_selections=4,
            )
            if picked:
                sub = df[df["university_name"].isin(picked)]
                dim_labels = [label for _, (label, _) in SCORING_WEIGHTS.items()]
                dim_cols = list(SCORING_WEIGHTS.keys())
                fig = go.Figure()
                palette = ["#4F46E5", "#8B5CF6", "#16A34A", "#F59E0B"]
                for i, (_, row) in enumerate(sub.iterrows()):
                    vals = [float(row[c]) if row[c] == row[c] else 0.0 for c in dim_cols]
                    text_vals = [f"{int(row[c])}" if row[c] == row[c] else "Missing" for c in dim_cols]
                    fig.add_trace(
                        go.Bar(
                            name=row["university_name"],
                            x=dim_labels,
                            y=vals,
                            text=text_vals,
                            textposition="auto",
                            marker_color=palette[i % len(palette)],
                        )
                    )
                fig.update_layout(
                    barmode="group",
                    height=360,
                    margin=dict(l=10, r=10, t=20, b=20),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(title="Dimension score (0–100)", range=[0, 108]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with tab_evidence:
        left_e, right_e = st.columns([1.0, 1.0], gap="large")
        with left_e:
            with st.container(border=True):
                st.subheader("Top 5 institutions explained")
                top5 = get_top_five_summary(df)
                for _, row in top5.iterrows():
                    with st.expander(
                        f"#{int(row['rank'])} {row['university_name']} — Score {row['readiness_score']:.1f}",
                        expanded=(int(row["rank"]) == 1),
                    ):
                        st.write(row["scoring_rationale"])
                        st.markdown(f"- **AI/ML & Research:** {row['ai_ml_programmes_research']}")
                        st.markdown(f"- **Digital Infrastructure:** {row['digital_learning_infrastructure']}")
                        st.markdown(f"- **Industry Partnerships:** {row['industry_partnerships']}")
                        st.markdown(f"- **Innovation & Incubation:** {row['innovation_incubation_ecosystem']}")
                        st.caption(
                            f"Links: {row['public_evidence_links']} · Checked: {row['date_checked']} · "
                            f"Completeness: {row['evidence_completeness_pct']}%"
                        )
        with right_e:
            with st.container(border=True):
                st.subheader("Evidence & source inspector")
                selected_uni = st.selectbox(
                    "Inspect any university record",
                    options=df["university_name"].tolist(),
                )
                rec = df[df["university_name"] == selected_uni].iloc[0]
                i1, i2, i3 = st.columns(3)
                i1.metric("Readiness Score", f"{rec['readiness_score']:.1f} / 100")
                i2.metric("Evidence", f"{rec['evidence_completeness_pct']:.0f}%")
                i3.metric("Missing", rec["missing_dimensions"])
                st.write(f"**Official website:** {rec['official_website']}")
                st.write(f"**AI/ML & Research:** {rec['ai_ml_programmes_research']}")
                st.write(f"**Digital infrastructure:** {rec['digital_learning_infrastructure']}")
                st.write(f"**Industry partnerships:** {rec['industry_partnerships']}")
                st.write(f"**Innovation ecosystem:** {rec['innovation_incubation_ecosystem']}")
                st.write(f"**Scoring rationale:** {rec['scoring_rationale']}")
                st.caption(f"Evidence links: {rec['public_evidence_links']} · Date checked: {rec['date_checked']}")

    with tab_weights:
        with st.container(border=True):
            st.subheader("Readiness score breakdown")
            w_cols = st.columns(2, gap="large")
            items = list(SCORING_WEIGHTS.values())
            for idx, (label, weight) in enumerate(items):
                pct = int(round(weight * 100))
                with w_cols[idx % 2]:
                    st.markdown(
                        f"""
                        <div style="margin-bottom:0.75rem;">
                            <div style="display:flex;justify-content:space-between;font-size:0.88rem;font-weight:500;margin-bottom:4px;">
                                <span>{label}</span>
                                <span><strong>{pct}%</strong></span>
                            </div>
                            <div style="height:8px;background:#E2E8F0;border-radius:999px;overflow:hidden;">
                                <div style="width:{pct * 3.5}%;max-width:100%;height:100%;background:#4F46E5;border-radius:999px;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.caption(
                "Missing-evidence rule: When a university lacks public disclosure for a dimension, it is explicitly marked "
                "as Missing and excluded from the denominator—never treated as proof that the institution lacks capability."
            )


main()
