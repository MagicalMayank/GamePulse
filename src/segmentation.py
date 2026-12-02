"""Rule-based player segmentation and evidence-based retention hypotheses for GamePulse.

Note: Segmentation rules use only observation-window and tenure features available at snapshot t.
Retention hypotheses are explicitly framed as testable proposals requiring A/B experimentation,
not causal claims.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

SEGMENT_DEFINITIONS: Dict[str, str] = {
    "Highly Engaged": (
        "Active core players with sessions_14d >= 10, active_days_14d >= 6, "
        "and days_since_last_login <= 2."
    ),
    "Declining Engagement": (
        "Players with sessions_14d >= 4 whose recent 7-day session count dropped by >= 40% "
        "compared with the prior 7 days (sessions_7d <= 0.6 * sessions_prior_7d and sessions_prior_7d >= 3)."
    ),
    "At-Risk": (
        "Previously active players who have not logged in for 6 or more days "
        "(days_since_last_login >= 6) and were not already flagged as Declining Engagement."
    ),
    "New Players": (
        "Recently joined players with account_tenure_days <= 25 (excluding Highly Engaged, "
        "Declining Engagement, and At-Risk)."
    ),
    "Casual": (
        "Remaining steady, low-to-moderate frequency players (1-9 sessions in 14d, "
        "logged in within the last 5 days)."
    ),
}

SEGMENT_ORDER: List[str] = [
    "Highly Engaged",
    "Casual",
    "New Players",
    "Declining Engagement",
    "At-Risk",
]


def assign_player_segments(df: pd.DataFrame) -> pd.Series:
    """Assign deterministic, mutually exclusive behavioral segments in priority order."""
    highly_engaged = (
        (df["sessions_14d"] >= 10)
        & (df["active_days_14d"] >= 6)
        & (df["days_since_last_login"] <= 2)
    )
    declining = (
        (~highly_engaged)
        & (df["sessions_14d"] >= 4)
        & (df["sessions_prior_7d"] >= 3)
        & (df["sessions_7d"] <= 0.6 * df["sessions_prior_7d"])
    )
    at_risk = (~highly_engaged) & (~declining) & (df["days_since_last_login"] >= 6)
    new_players = (~highly_engaged) & (~declining) & (~at_risk) & (df["account_tenure_days"] <= 25)

    conditions = [highly_engaged, declining, at_risk, new_players]
    choices = ["Highly Engaged", "Declining Engagement", "At-Risk", "New Players"]
    return pd.Series(np.select(conditions, choices, default="Casual"), index=df.index, name="segment")


def summarize_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Compute segment-level population share, engagement, spend, and churn metrics."""
    work = df.copy()
    if "segment" not in work.columns:
        work["segment"] = assign_player_segments(work)

    has_churn = "churn" in work.columns
    agg_spec = {
        "player_count": ("player_id", "count"),
        "avg_sessions_14d": ("sessions_14d", "mean"),
        "avg_duration_14d": ("avg_session_duration_14d", "mean"),
        "avg_days_since_login": ("days_since_last_login", "mean"),
        "avg_win_rate": ("win_rate_14d", "mean"),
        "avg_spend_14d": ("total_spend_14d", "mean"),
    }
    if has_churn:
        agg_spec["churn_rate"] = ("churn", "mean")

    summary = work.groupby("segment", as_index=False).agg(**agg_spec)
    summary["share_pct"] = (100.0 * summary["player_count"] / len(work)).round(2)
    if has_churn:
        summary["churn_rate_pct"] = (100.0 * summary["churn_rate"]).round(2)

    order_map = {name: i for i, name in enumerate(SEGMENT_ORDER)}
    summary["_ord"] = summary["segment"].map(order_map).fillna(99)
    summary = summary.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    return summary


def generate_retention_hypotheses(segment_summary: pd.DataFrame) -> List[Dict[str, str]]:
    """Return structured, evidence-based retention hypotheses (not causal claims)."""
    seg_lookup = segment_summary.set_index("segment").to_dict(orient="index")

    declining_churn = seg_lookup.get("Declining Engagement", {}).get("churn_rate_pct", "elevated")
    at_risk_churn = seg_lookup.get("At-Risk", {}).get("churn_rate_pct", "elevated")
    new_churn = seg_lookup.get("New Players", {}).get("churn_rate_pct", "moderate")
    highly_churn = seg_lookup.get("Highly Engaged", {}).get("churn_rate_pct", "low")

    return [
        {
            "id": "H1",
            "target_segment": "Declining Engagement",
            "observation": (
                f"Players showing a >=40% week-over-week drop in session frequency exhibit an observed "
                f"7-day churn rate of {declining_churn}% (compared with {highly_churn}% in Highly Engaged players)."
            ),
            "hypothesis": (
                "Re-engaging Declining Engagement players with personalized goal reminders or a mid-week "
                "milestone event may reduce 7-day inactivity relative to a no-message control group."
            ),
            "proposed_experiment": (
                "Randomized A/B test on eligible Declining Engagement players (50/50 split) testing an "
                "opt-in weekend quest prompt vs. standard experience, measuring 7-day return rate and opt-out rate."
            ),
            "ethical_guardrail": "Limit notification frequency and avoid FOMO timers or manipulative dark patterns.",
        },
        {
            "id": "H2",
            "target_segment": "At-Risk",
            "observation": (
                f"Players inactive for 6+ days within the 14-day window show a {at_risk_churn}% 7-day churn rate."
            ),
            "hypothesis": (
                "Surfacing a low-friction return summary ('what changed since your last session' + casual mode match) "
                "may help lapsed players resume play without overwhelming complexity."
            ),
            "proposed_experiment": (
                "A/B test targeting players crossing days_since_last_login >= 6 with an email/launcher "
                "changelog digest vs. holdout control, tracking 7-day and 28-day retention."
            ),
            "ethical_guardrail": "Respect player communication preferences and avoid aggressive re-engagement spam.",
        },
        {
            "id": "H3",
            "target_segment": "New Players",
            "observation": (
                f"New players (<=25 days tenure) experience a {new_churn}% 7-day churn rate; early progression "
                "and match-outcome friction frequently co-occur with early drop-off."
            ),
            "hypothesis": (
                "Smoothing early onboarding pacing and skill-based matchmaking during the first 14 days may "
                "correlate with improved Week-2 cohort retention."
            ),
            "proposed_experiment": (
                "Cohort A/B test comparing guided starter milestones vs. current onboarding on newly registered "
                "accounts, evaluated on Day-7 and Day-14 retention."
            ),
            "ethical_guardrail": "Ensure fair matchmaking transparency and never artificially rig competitive matches.",
        },
    ]
