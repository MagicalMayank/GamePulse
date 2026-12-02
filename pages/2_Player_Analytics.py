"""Page 2: Player Analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_utils import inject_shared_chrome, load_snapshots, query_player_activity_from_sqlite

st.set_page_config(page_title="Player Analytics | GamePulse", page_icon="🕹️", layout="wide")
inject_shared_chrome(
    page_title="Player Analytics",
    subtitle="Inspect an individual fictional player's SQLite activity history, sessions, simulated spend, and population benchmarks.",
)

snapshots = load_snapshots()
test_df = snapshots[snapshots["split"] == "test"].copy()
all_player_ids = sorted(test_df["player_id"].unique().tolist())

col_search, col_seg = st.columns([2, 1])
with col_seg:
    seg_filter = st.selectbox("Filter by Segment (Test Snapshot)", ["All"] + sorted(test_df["segment"].unique().tolist()))

filtered_ids = (
    all_player_ids
    if seg_filter == "All"
    else sorted(test_df.loc[test_df["segment"] == seg_filter, "player_id"].unique().tolist())
)

with col_search:
    typed_id = st.text_input("Search Fictional Player ID (e.g. GP-00012)", value="").strip().upper()
    if typed_id and typed_id in all_player_ids:
        selected_id = typed_id
    else:
        if typed_id and typed_id not in all_player_ids:
            st.warning(f"Player ID '{typed_id}' not found in eligible test snapshot. Showing dropdown selection.")
        selected_id = st.selectbox("Or Select Fictional Player ID", filtered_ids, index=0)

profile_df, sessions_df, txns_df = query_player_activity_from_sqlite(selected_id)
snap_row = test_df[test_df["player_id"] == selected_id].iloc[0]

# Profile strip (two clean 3-column rows so labels and values never truncate)
p1, p2, p3 = st.columns(3)
p1.metric("Player ID", selected_id)
p2.metric("Device Type", str(snap_row["device_type"]))
p3.metric("Acquisition Channel", str(snap_row["acquisition_channel"]))

p4, p5, p6 = st.columns(3)
p4.metric("Region", str(snap_row["player_region"]))
p5.metric("Behavioral Segment", str(snap_row["segment"]))
p6.metric("Est. Level (at t)", int(snap_row["estimated_level_at_t"]))

st.markdown("---")
st.subheader("14-Day Snapshot Metrics vs. Population Average")

pop_means = {
    "sessions_14d": float(test_df["sessions_14d"].mean()),
    "avg_session_duration_14d": float(test_df["avg_session_duration_14d"].mean()),
    "levels_completed_14d": float(test_df["levels_completed_14d"].mean()),
    "win_rate_14d": float(test_df["win_rate_14d"].mean()),
    "total_spend_14d": float(test_df["total_spend_14d"].mean()),
}

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("14d Sessions", int(snap_row["sessions_14d"]), delta=f"{snap_row['sessions_14d'] - pop_means['sessions_14d']:+.1f} vs avg")
m2.metric("Avg Duration (min)", f"{snap_row['avg_session_duration_14d']:.1f}", delta=f"{snap_row['avg_session_duration_14d'] - pop_means['avg_session_duration_14d']:+.1f} vs avg")
m3.metric("14d Levels Completed", int(snap_row["levels_completed_14d"]), delta=f"{snap_row['levels_completed_14d'] - pop_means['levels_completed_14d']:+.1f} vs avg")
m4.metric("14d Win Rate", f"{snap_row['win_rate_14d'] * 100:.1f}%", delta=f"{(snap_row['win_rate_14d'] - pop_means['win_rate_14d']) * 100:+.1f}% vs avg")
m5.metric("14d Simulated Spend", f"${snap_row['total_spend_14d']:.2f}", delta=f"${snap_row['total_spend_14d'] - pop_means['total_spend_14d']:+.2f} vs avg")

# Benchmark bar chart (normalized ratio to population mean)
bench_rows = []
labels_map = {
    "sessions_14d": "14d Sessions",
    "avg_session_duration_14d": "Avg Duration",
    "levels_completed_14d": "Levels Completed",
    "win_rate_14d": "Win Rate",
    "total_spend_14d": "14d Spend",
}
for k, label in labels_map.items():
    pop_val = max(pop_means[k], 1e-6)
    bench_rows.append({"Metric": label, "Player / Population Mean Ratio": float(snap_row[k]) / pop_val, "Player Value": float(snap_row[k]), "Population Mean": pop_val})

bench_df = pd.DataFrame(bench_rows)

c_left, c_right = st.columns(2)
with c_left:
    fig_bench = go.Figure()
    fig_bench.add_trace(go.Bar(x=bench_df["Metric"], y=bench_df["Player / Population Mean Ratio"], marker_color="#38BDF8", name="Player Relative Index"))
    fig_bench.add_hline(y=1.0, line_dash="dash", line_color="#F59E0B", annotation_text="Population Mean (1.0x)")
    fig_bench.update_layout(title="Player Metrics Indexed to Population Mean (1.0 = Average)", yaxis_title="Ratio to Population Mean", height=360)
    st.plotly_chart(fig_bench, use_container_width=True)

with c_right:
    if len(sessions_df) > 0:
        sess_daily = sessions_df.copy()
        sess_daily["date"] = pd.to_datetime(sess_daily["session_date"]).dt.date
        daily_agg = sess_daily.groupby("date", as_index=False).agg(sessions=("session_id", "count"), minutes=("session_duration", "sum"))
        fig_hist = px.bar(
            daily_agg,
            x="date",
            y="minutes",
            hover_data=["sessions"],
            title=f"Full Playtime History for {selected_id} (Minutes / Day)",
            labels={"date": "Date", "minutes": "Total Minutes"},
            color_discrete_sequence=["#34D399"],
            height=360,
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("No gameplay sessions recorded for this player.")

st.markdown("---")
st.subheader(f"Recent Sessions ({len(sessions_df)} total recorded)")
st.dataframe(sessions_df.head(20), use_container_width=True, hide_index=True)

st.subheader(f"Simulated Transactions ({len(txns_df)} total)")
if len(txns_df) > 0:
    st.metric("Lifetime Simulated Spend", f"${txns_df['purchase_amount'].sum():.2f}")
    st.dataframe(txns_df, use_container_width=True, hide_index=True)
else:
    st.info("No simulated purchases recorded for this player.")
