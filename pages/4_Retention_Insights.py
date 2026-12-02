"""Page 4: Retention Insights (Cohorts, Segments & Testable Hypotheses)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard_utils import (
    inject_shared_chrome,
    load_retention_hypotheses,
    load_snapshots,
    load_sql_output,
)
from src.segmentation import SEGMENT_DEFINITIONS, summarize_segments

st.set_page_config(page_title="Retention Insights | GamePulse", page_icon="🧭", layout="wide")
inject_shared_chrome(
    page_title="Retention Insights & Player Segmentation",
    subtitle="Registration cohort retention, behavioral player segments, and evidence-based retention hypotheses for A/B testing.",
)

snapshots = load_snapshots()
test_df = snapshots[snapshots["split"] == "test"].copy()
cohort_df = load_sql_output("seven_day_cohort_retention")
seg_summary = summarize_segments(test_df)
hypotheses = load_retention_hypotheses()

st.subheader("1. Weekly Registration Cohort Retention (SQL Analytics)")
heat_df = cohort_df.set_index("cohort_week")[["day0_pct", "w1_retention_pct", "w2_retention_pct", "w3_retention_pct", "w4_retention_pct"]]
heat_df.columns = ["Day 0", "Week 1 (D1-7)", "Week 2 (D8-14)", "Week 3 (D15-21)", "Week 4 (D22-28)"]

fig_heat = px.imshow(
    heat_df,
    text_auto=".1f",
    color_continuous_scale="YlGnBu",
    aspect="auto",
    title="7-Day Cohort Retention Heatmap (% of Registered Cohort Active)",
    labels=dict(x="Retention Window", y="Registration Cohort Week", color="Retention %"),
    height=440,
)
st.plotly_chart(fig_heat, use_container_width=True)

st.markdown("---")
st.subheader("2. Behavioral Player Segments (Snapshot 2025-12-14)")

c1, c2 = st.columns(2)
with c1:
    fig_seg_churn = px.bar(
        seg_summary,
        x="segment",
        y="churn_rate_pct",
        text="churn_rate_pct",
        color="segment",
        title="7-Day Churn Rate (%) by Segment",
        labels={"segment": "Segment", "churn_rate_pct": "Churn Rate (%)"},
        height=370,
    )
    fig_seg_churn.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_seg_churn.update_layout(showlegend=False, margin=dict(l=20, r=20, t=50, b=50), yaxis_range=[0, max(seg_summary["churn_rate_pct"]) * 1.18])
    st.plotly_chart(fig_seg_churn, use_container_width=True)

with c2:
    fig_seg_share = px.bar(
        seg_summary,
        x="segment",
        y="share_pct",
        text="share_pct",
        color="segment",
        title="Population Share (%) by Segment",
        labels={"segment": "Segment", "share_pct": "Share (%)"},
        height=370,
    )
    fig_seg_share.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_seg_share.update_layout(showlegend=False, margin=dict(l=20, r=20, t=50, b=50), yaxis_range=[0, max(seg_summary["share_pct"]) * 1.18])
    st.plotly_chart(fig_seg_share, use_container_width=True)

st.dataframe(
    seg_summary[
        ["segment", "player_count", "share_pct", "churn_rate_pct", "avg_sessions_14d", "avg_duration_14d", "avg_days_since_login", "avg_spend_14d"]
    ].round(2),
    use_container_width=True,
    hide_index=True,
)

with st.expander("Exact Segment Rule Definitions (Evaluated Strictly on <= t)"):
    defs_df = pd.DataFrame([{"Segment": k, "Rule Definition": v} for k, v in SEGMENT_DEFINITIONS.items()])
    st.table(defs_df)

st.markdown("---")
st.subheader("3. Evidence-Based Retention Hypotheses (Proposed for A/B Testing)")
st.warning(
    "Important: The items below are **testable retention hypotheses**, not causal claims. "
    "No intervention should be assumed to improve retention without a randomized controlled A/B experiment."
)

for h in hypotheses:
    st.markdown(
        f"""
        <div class="hypothesis-card">
            <h4>{h['id']} — Target Segment: {h['target_segment']} (Hypothesis)</h4>
            <p><strong>Observed Pattern:</strong> {h['observation']}</p>
            <p><strong>Hypothesis:</strong> {h['hypothesis']}</p>
            <p><strong>Proposed Controlled Experiment:</strong> {h['proposed_experiment']}</p>
            <p><strong>Ethical Guardrail:</strong> {h['ethical_guardrail']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
