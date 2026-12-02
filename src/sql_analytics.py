"""SQL analytics runner and Python cross-validation for GamePulse."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_FILE = PROJECT_ROOT / "sql" / "analytics_queries.sql"
DEFAULT_SNAPSHOT_DATE = "2025-12-14"


def parse_named_queries(sql_path: Path | str = SQL_FILE) -> Dict[str, str]:
    """Parse `-- name: <query_name>` blocks from `analytics_queries.sql`."""
    content = Path(sql_path).read_text(encoding="utf-8")
    queries: Dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("-- name:"):
            if current_name and buffer:
                queries[current_name] = "\n".join(buffer).strip()
                buffer = []
            current_name = stripped.split(":", 1)[1].strip()
        elif current_name is not None:
            buffer.append(line)

    if current_name and buffer:
        queries[current_name] = "\n".join(buffer).strip()

    return queries


def run_all_sql_analytics(
    db_path: Path | str,
    snapshot_date: str = DEFAULT_SNAPSHOT_DATE,
) -> Dict[str, pd.DataFrame]:
    """Execute all documented SQL analytics queries against SQLite."""
    queries = parse_named_queries()
    results: Dict[str, pd.DataFrame] = {}
    with sqlite3.connect(db_path) as conn:
        for name, sql in queries.items():
            params = {"snapshot_date": snapshot_date} if ":snapshot_date" in sql else {}
            results[name] = pd.read_sql_query(sql, conn, params=params)
    return results


def validate_sql_against_pandas(
    db_path: Path | str,
    players: pd.DataFrame,
    sessions: pd.DataFrame,
    transactions: pd.DataFrame,
    snapshot_date: str = DEFAULT_SNAPSHOT_DATE,
) -> Dict[str, bool]:
    """Cross-validate key SQL analytics outputs against equivalent Pandas computations."""
    sql_res = run_all_sql_analytics(db_path, snapshot_date=snapshot_date)
    checks: Dict[str, bool] = {}

    # 1. DAU check
    s = sessions.copy()
    s["activity_date"] = pd.to_datetime(s["session_date"]).dt.strftime("%Y-%m-%d")
    pd_dau = (
        s.groupby("activity_date", as_index=False)
        .agg(dau=("player_id", "nunique"), total_sessions=("session_id", "count"))
        .sort_values("activity_date")
        .reset_index(drop=True)
    )
    sql_dau = sql_res["daily_active_players"][["activity_date", "dau", "total_sessions"]].sort_values("activity_date").reset_index(drop=True)
    checks["dau_matches_pandas"] = bool(
        len(pd_dau) == len(sql_dau)
        and np.array_equal(pd_dau["dau"].to_numpy(), sql_dau["dau"].to_numpy())
        and np.array_equal(pd_dau["total_sessions"].to_numpy(), sql_dau["total_sessions"].to_numpy())
    )

    # 2. Purchase total spend check
    pd_spend = (
        transactions.groupby("purchase_category", as_index=False)["purchase_amount"]
        .sum()
        .sort_values("purchase_category")
        .reset_index(drop=True)
    )
    sql_spend = (
        sql_res["purchase_spending_summary"][["purchase_category", "total_simulated_spend"]]
        .sort_values("purchase_category")
        .reset_index(drop=True)
    )
    checks["spend_matches_pandas"] = bool(
        np.allclose(pd_spend["purchase_amount"].to_numpy(), sql_spend["total_simulated_spend"].to_numpy(), atol=1e-2)
    )

    # 3. Snapshot churn rate by device check
    t = pd.Timestamp(snapshot_date)
    obs_start = t - pd.Timedelta(days=13)
    pred_start = t + pd.Timedelta(days=1)
    pred_end = t + pd.Timedelta(days=7)

    p = players.copy()
    p["reg_dt"] = pd.to_datetime(p["registration_date"]).dt.normalize()
    s_dt = pd.to_datetime(s["session_date"]).dt.normalize()

    obs_active_ids = set(s.loc[(s_dt >= obs_start) & (s_dt <= t), "player_id"])
    elig_p = p[(p["reg_dt"] <= obs_start) & (p["player_id"].isin(obs_active_ids))].copy()
    future_ids = set(s.loc[(s_dt >= pred_start) & (s_dt <= pred_end), "player_id"])
    elig_p["churn"] = (~elig_p["player_id"].isin(future_ids)).astype(int)

    pd_device = elig_p.groupby("device_type")["churn"].agg(["count", "sum"]).sort_index()
    sql_device = (
        sql_res["churn_by_device_and_channel"]
        .groupby("device_type")[["eligible_players", "churned_players"]]
        .sum()
        .sort_index()
    )
    checks["churn_by_device_matches_pandas"] = bool(
        np.array_equal(pd_device["count"].to_numpy(), sql_device["eligible_players"].to_numpy())
        and np.array_equal(pd_device["sum"].to_numpy(), sql_device["churned_players"].to_numpy())
    )

    return checks
