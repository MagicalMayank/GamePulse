"""Page 1: Executive Overview."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_utils import inject_shared_chrome, load_snapshots, load_sql_output

st.set_page_config(page_title="Overview | GamePulse", page_icon="📊", layout="wide")
inject_shared_chrome(
    page_title="Executive Overview",
    subtitle="Eligible snapshot population health, engagement averages, daily/weekly activity trends, and retention breakdown.",
)

snapshots = load_snapshots()
test_df = snapshots[snapshots["split"] == "test"].copy()
dau_df = load_sql_output("daily_active_players")
wau_df = load_sql_output("weekly_active_players")
device_channel_sql = load_sql_output("churn_by_device_and_channel")

total_elig = len(test_df)
churned_cnt = int(test_df["churn"].sum())
retained_cnt = total_elig - churned_cnt
churn_rate = 100.0 * test_df["churn"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Eligible Players (Test Snapshot)", f"{total_elig:,}")
k2.metric("Retained (Next 7d)", f"{retained_cnt:,}")
k3.metric("Churned (Next 7d)", f"{churned_cnt:,}")
k4.metric("7-Day Churn Rate", f"{churn_rate:.2f}%")
k5.metric("Avg 14d Sessions / Player", f"{test_df['sessions_14d'].mean():.2f}")

e1, e2, e3, e4 = st.columns(4)
e1.metric("Avg Session Duration", f"{test_df['avg_session_duration_14d'].mean():.1f} min")
e2.metric("Avg Levels Completed (14d)", f"{test_df['levels_completed_14d'].mean():.2f}")
e3.metric("Avg Match Win Rate", f"{test_df['win_rate_14d'].mean() * 100:.1f}%")
e4.metric("14d Spender Share", f"{test_df['has_purchased_14d'].mean() * 100:.1f}%")

st.markdown("---")
col1, col2 = st.columns([2, 1])

with col1:
    dau_df["dau_7d_ma"] = dau_df["dau"].rolling(7).mean()
    fig_dau = go.Figure()
    fig_dau.add_trace(go.Scatter(x=dau_df["activity_date"], y=dau_df["dau"], name="Daily Active Players", line=dict(color="#38BDF8", width=1.8)))
    fig_dau.add_trace(go.Scatter(x=dau_df["activity_date"], y=dau_df["dau_7d_ma"], name="7-Day Rolling Mean", line=dict(color="#F59E0B", width=2.5)))
    fig_dau.update_layout(title="Daily Active Players (DAU) Over 120-Day Simulation", xaxis_title="Date", yaxis_title="Unique Players", height=370)
    st.plotly_chart(fig_dau, use_container_width=True)

with col2:
    fig_wau = px.bar(
        wau_df,
        x="week_start_date",
        y="wau",
        title="Weekly Active Players (WAU)",
        labels={"week_start_date": "Week Start", "wau": "Weekly Active Players"},
        color_discrete_sequence=["#6366F1"],
        height=370,
    )
    st.plotly_chart(fig_wau, use_container_width=True)

st.markdown("---")
c_left, c_right = st.columns(2)

with c_left:
    dev_summary = (
        test_df.groupby("device_type", as_index=False)
        .agg(players=("player_id", "count"), churn_rate_pct=("churn", lambda s: round(100.0 * s.mean(), 2)))
        .sort_values("churn_rate_pct", ascending=False)
    )
    fig_dev = px.bar(
        dev_summary,
        x="device_type",
        y="churn_rate_pct",
        text="churn_rate_pct",
        color="device_type",
        title="7-Day Churn Rate (%) by Device Type",
        labels={"device_type": "Device Type", "churn_rate_pct": "Churn Rate (%)"},
        height=360,
    )
    fig_dev.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_dev.update_layout(showlegend=False, margin=dict(l=20, r=20, t=50, b=40), yaxis_range=[0, max(dev_summary["churn_rate_pct"]) * 1.18])
    st.plotly_chart(fig_dev, use_container_width=True)

with c_right:
    ch_summary = (
        test_df.groupby("acquisition_channel", as_index=False)
        .agg(players=("player_id", "count"), churn_rate_pct=("churn", lambda s: round(100.0 * s.mean(), 2)))
        .sort_values("churn_rate_pct", ascending=False)
    )
    fig_ch = px.bar(
        ch_summary,
        x="acquisition_channel",
        y="churn_rate_pct",
        text="churn_rate_pct",
        color="acquisition_channel",
        title="7-Day Churn Rate (%) by Channel",
        labels={"acquisition_channel": "Acquisition Channel", "churn_rate_pct": "Churn Rate (%)"},
        height=360,
    )
    fig_ch.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_ch.update_layout(showlegend=False, margin=dict(l=20, r=20, t=50, b=40), yaxis_range=[0, max(ch_summary["churn_rate_pct"]) * 1.18])
    st.plotly_chart(fig_ch, use_container_width=True)

with st.expander("View SQL Analytics Table: Churn by Device & Acquisition Channel"):
    st.dataframe(device_channel_sql, use_container_width=True, hide_index=True)
