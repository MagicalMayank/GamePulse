"""Leakage-free snapshot construction and behavioural feature engineering for GamePulse.

Operational Churn Definition:
- Prediction snapshot date: t
- Observation window: [t - 13 days, t] (14 calendar days ending on and including t)
- Prediction window: [t + 1 day, t + 7 days] (7 calendar days immediately after t)
- Target label: churn = 1 if player has 0 recorded sessions in [t + 1, t + 7], else 0.
- Eligibility: registration_date <= t - 13 days, complete future window in dataset,
  and >= 1 session in [t - 13 days, t] (active-at-snapshot cohort).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SNAPSHOT_SPLITS: Dict[str, str] = {
    "2025-10-12": "train",
    "2025-11-02": "train",
    "2025-11-23": "validation",
    "2025-12-14": "test",
}

NUMERIC_FEATURES: List[str] = [
    "sessions_7d",
    "sessions_prior_7d",
    "sessions_14d",
    "active_days_14d",
    "avg_session_duration_14d",
    "total_session_duration_14d",
    "std_session_duration_14d",
    "days_since_last_login",
    "sessions_trend_diff",
    "activity_change_ratio",
    "duration_trend_diff",
    "levels_completed_14d",
    "avg_levels_per_session_14d",
    "total_wins_14d",
    "total_losses_14d",
    "win_rate_14d",
    "in_game_actions_14d",
    "actions_per_minute_14d",
    "weekend_session_share_14d",
    "purchase_frequency_14d",
    "total_spend_14d",
    "has_purchased_14d",
    "lifetime_spend_to_t",
    "account_tenure_days",
    "estimated_level_at_t",
]

CATEGORICAL_FEATURES: List[str] = [
    "device_type",
    "acquisition_channel",
    "player_region",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "sessions_7d": "Sessions recorded during recent 7 days [t-6, t].",
    "sessions_prior_7d": "Sessions recorded during earlier 7 days [t-13, t-7].",
    "sessions_14d": "Total sessions in 14-day observation window [t-13, t].",
    "active_days_14d": "Distinct calendar days with >= 1 session in [t-13, t].",
    "avg_session_duration_14d": "Mean session duration (minutes) in [t-13, t].",
    "total_session_duration_14d": "Total playtime (minutes) in [t-13, t].",
    "std_session_duration_14d": "Sample std dev of session duration in [t-13, t] (0 if < 2 sessions).",
    "days_since_last_login": "Calendar days from last session in [t-13, t] to snapshot date t.",
    "sessions_trend_diff": "Change in session count: sessions_7d - sessions_prior_7d.",
    "activity_change_ratio": "Smoothed activity ratio: (sessions_7d + 1) / (sessions_prior_7d + 1).",
    "duration_trend_diff": "Change in total minutes: recent 7d duration minus prior 7d duration.",
    "levels_completed_14d": "Total progression levels completed in [t-13, t].",
    "avg_levels_per_session_14d": "Average levels completed per session in [t-13, t].",
    "total_wins_14d": "Total match wins in [t-13, t].",
    "total_losses_14d": "Total match losses in [t-13, t].",
    "win_rate_14d": "Wins / (wins + losses) in [t-13, t] (0.5 if 0 total matches).",
    "in_game_actions_14d": "Total recorded in-game actions in [t-13, t].",
    "actions_per_minute_14d": "In-game actions per minute of playtime in [t-13, t].",
    "weekend_session_share_14d": "Share of 14-day sessions occurring on Fri-Sun.",
    "purchase_frequency_14d": "Simulated transactions in [t-13, t].",
    "total_spend_14d": "Simulated USD spend in [t-13, t].",
    "has_purchased_14d": "1 if player made >= 1 simulated purchase in [t-13, t], else 0.",
    "lifetime_spend_to_t": "Cumulative simulated USD spend on or before snapshot date t.",
    "account_tenure_days": "Days elapsed between registration_date and snapshot date t.",
    "estimated_level_at_t": "Baseline player_level plus cumulative levels completed up to t.",
    "device_type": "Primary platform (PC, Console, Mobile).",
    "acquisition_channel": "Simulated player acquisition source.",
    "player_region": "Broad simulated region category.",
}


def build_snapshot_features(
    players: pd.DataFrame,
    sessions: pd.DataFrame,
    transactions: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    include_label: bool = True,
) -> pd.DataFrame:
    """Build leakage-free player-level features for a single snapshot date `t`.

    All features strictly use records with date <= t.
    If `include_label=True`, verifies the dataset covers [t+1, t+7] and computes `churn`.
    """
    t = pd.Timestamp(snapshot_date).normalize()
    obs_start = t - pd.Timedelta(days=13)
    recent_start = t - pd.Timedelta(days=6)
    pred_start = t + pd.Timedelta(days=1)
    pred_end = t + pd.Timedelta(days=7)

    p = players.copy()
    p["reg_dt"] = pd.to_datetime(p["registration_date"]).dt.normalize()

    s = sessions.copy()
    s["session_dt"] = pd.to_datetime(s["session_date"]).dt.normalize()

    tr = transactions.copy()
    if len(tr) > 0:
        tr["txn_dt"] = pd.to_datetime(tr["transaction_date"]).dt.normalize()
    else:
        tr["txn_dt"] = pd.Series(dtype="datetime64[ns]")

    if include_label:
        max_data_date = s["session_dt"].max()
        if pd.isna(max_data_date) or max_data_date < pred_end:
            raise ValueError(
                f"Dataset max session date ({max_data_date}) is earlier than prediction window end ({pred_end})."
            )

    # Filter observation window sessions strictly <= t
    s_obs = s[(s["session_dt"] >= obs_start) & (s["session_dt"] <= t)].copy()
    s_obs["is_recent_7d"] = s_obs["session_dt"] >= recent_start
    s_obs["is_weekend"] = s_obs["session_dt"].dt.day_of_week >= 4

    # Eligible players: complete 14d observation window & active in [t-13, t]
    active_ids = set(s_obs["player_id"].unique())
    elig_p = p[(p["reg_dt"] <= obs_start) & (p["player_id"].isin(active_ids))].copy()

    if elig_p.empty:
        return pd.DataFrame(columns=["player_id", "snapshot_date"] + ALL_FEATURES + (["churn"] if include_label else []))

    s_obs = s_obs[s_obs["player_id"].isin(elig_p["player_id"])].copy()
    s_obs["recent_duration"] = np.where(s_obs["is_recent_7d"], s_obs["session_duration"], 0.0)
    s_obs["prior_duration"] = np.where(~s_obs["is_recent_7d"], s_obs["session_duration"], 0.0)

    agg_sess = (
        s_obs.groupby("player_id")
        .agg(
            sessions_14d=("session_id", "count"),
            sessions_7d=("is_recent_7d", "sum"),
            active_days_14d=("session_dt", "nunique"),
            avg_session_duration_14d=("session_duration", "mean"),
            total_session_duration_14d=("session_duration", "sum"),
            std_session_duration_14d=("session_duration", "std"),
            last_session_dt=("session_dt", "max"),
            recent_duration_7d=("recent_duration", "sum"),
            prior_duration_7d=("prior_duration", "sum"),
            levels_completed_14d=("levels_completed", "sum"),
            total_wins_14d=("wins", "sum"),
            total_losses_14d=("losses", "sum"),
            in_game_actions_14d=("in_game_actions", "sum"),
            weekend_sessions_14d=("is_weekend", "sum"),
        )
        .reset_index()
    )

    agg_sess["sessions_7d"] = agg_sess["sessions_7d"].astype(int)
    agg_sess["sessions_prior_7d"] = (agg_sess["sessions_14d"] - agg_sess["sessions_7d"]).astype(int)
    agg_sess["std_session_duration_14d"] = agg_sess["std_session_duration_14d"].fillna(0.0)
    agg_sess["days_since_last_login"] = (t - agg_sess["last_session_dt"]).dt.days.astype(int)
    agg_sess["sessions_trend_diff"] = agg_sess["sessions_7d"] - agg_sess["sessions_prior_7d"]
    agg_sess["activity_change_ratio"] = (agg_sess["sessions_7d"] + 1.0) / (agg_sess["sessions_prior_7d"] + 1.0)
    agg_sess["duration_trend_diff"] = agg_sess["recent_duration_7d"] - agg_sess["prior_duration_7d"]
    agg_sess["avg_levels_per_session_14d"] = agg_sess["levels_completed_14d"] / agg_sess["sessions_14d"]

    total_matches = agg_sess["total_wins_14d"] + agg_sess["total_losses_14d"]
    agg_sess["win_rate_14d"] = np.where(
        total_matches > 0,
        agg_sess["total_wins_14d"] / np.maximum(total_matches, 1),
        0.5,
    )
    agg_sess["actions_per_minute_14d"] = agg_sess["in_game_actions_14d"] / np.maximum(
        agg_sess["total_session_duration_14d"], 1.0
    )
    agg_sess["weekend_session_share_14d"] = agg_sess["weekend_sessions_14d"] / agg_sess["sessions_14d"]

    # Cumulative levels up to t (strictly <= t, avoiding future leakage)
    s_to_t = s[(s["session_dt"] <= t) & (s["player_id"].isin(elig_p["player_id"]))]
    cum_levels = s_to_t.groupby("player_id")["levels_completed"].sum().rename("cum_levels_to_t")

    # Observation-window and lifetime transactions strictly <= t
    tr_obs = tr[(tr["txn_dt"] >= obs_start) & (tr["txn_dt"] <= t) & (tr["player_id"].isin(elig_p["player_id"]))]
    agg_txn_obs = (
        tr_obs.groupby("player_id")
        .agg(
            purchase_frequency_14d=("transaction_id", "count"),
            total_spend_14d=("purchase_amount", "sum"),
        )
        .reset_index()
    )

    tr_to_t = tr[(tr["txn_dt"] <= t) & (tr["player_id"].isin(elig_p["player_id"]))]
    agg_txn_life = tr_to_t.groupby("player_id")["purchase_amount"].sum().rename("lifetime_spend_to_t")

    # Assemble dataframe
    df = elig_p[["player_id", "reg_dt", "player_region", "device_type", "acquisition_channel", "player_level"]].merge(
        agg_sess, on="player_id", how="inner"
    )
    df = df.merge(agg_txn_obs, on="player_id", how="left")
    df = df.merge(agg_txn_life, on="player_id", how="left")
    df = df.merge(cum_levels, on="player_id", how="left")

    df["purchase_frequency_14d"] = df["purchase_frequency_14d"].fillna(0).astype(int)
    df["total_spend_14d"] = df["total_spend_14d"].fillna(0.0).round(2)
    df["has_purchased_14d"] = (df["purchase_frequency_14d"] > 0).astype(int)
    df["lifetime_spend_to_t"] = df["lifetime_spend_to_t"].fillna(0.0).round(2)
    df["cum_levels_to_t"] = df["cum_levels_to_t"].fillna(0).astype(int)
    df["account_tenure_days"] = (t - df["reg_dt"]).dt.days.astype(int)
    df["estimated_level_at_t"] = (df["player_level"] + df["cum_levels_to_t"]).astype(int)
    df["snapshot_date"] = t.strftime("%Y-%m-%d")

    # Round float columns for readability
    float_cols = [
        "avg_session_duration_14d",
        "total_session_duration_14d",
        "std_session_duration_14d",
        "activity_change_ratio",
        "duration_trend_diff",
        "avg_levels_per_session_14d",
        "win_rate_14d",
        "actions_per_minute_14d",
        "weekend_session_share_14d",
    ]
    for col in float_cols:
        df[col] = df[col].round(4)

    keep_cols = ["player_id", "snapshot_date"] + ALL_FEATURES

    if include_label:
        s_future = s[(s["session_dt"] >= pred_start) & (s["session_dt"] <= pred_end)]
        retained_ids = set(s_future["player_id"].unique())
        df["churn"] = (~df["player_id"].isin(retained_ids)).astype(int)
        keep_cols.append("churn")

    return df[keep_cols].sort_values("player_id").reset_index(drop=True)


def build_multi_snapshot_dataset(
    players: pd.DataFrame,
    sessions: pd.DataFrame,
    transactions: pd.DataFrame,
    snapshot_splits: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Construct chronological train/validation/test snapshot dataset with disjoint windows."""
    splits = snapshot_splits or SNAPSHOT_SPLITS
    frames: List[pd.DataFrame] = []
    for snap_date, split_name in splits.items():
        snap_df = build_snapshot_features(players, sessions, transactions, snap_date, include_label=True)
        snap_df["split"] = split_name
        frames.append(snap_df)
    combined = pd.concat(frames, ignore_index=True)
    return combined
