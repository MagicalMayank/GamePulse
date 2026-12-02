"""Automated tests for data validation, SQL analytics parity, and leakage-free feature engineering."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generation import generate_synthetic_dataset
from src.data_processing import build_sqlite_database, validate_and_clean_data
from src.feature_engineering import ALL_FEATURES, build_snapshot_features
from src.segmentation import assign_player_segments
from src.sql_analytics import validate_sql_against_pandas


def _mini_tables():
    players = pd.DataFrame(
        [
            {
                "player_id": "GP-00001",
                "registration_date": "2025-09-01",
                "player_region": "North America",
                "device_type": "PC",
                "acquisition_channel": "Organic",
                "player_level": 1,
            },
            {
                "player_id": "GP-00002",
                "registration_date": "2025-09-01",
                "player_region": "Europe",
                "device_type": "Mobile",
                "acquisition_channel": "Paid Search",
                "player_level": 3,
            },
            {
                "player_id": "GP-00003",
                "registration_date": "2025-10-10",  # Too recent for snapshot 2025-10-15 (needs <= 2025-10-02)
                "player_region": "Asia-Pacific",
                "device_type": "Console",
                "acquisition_channel": "Social Media",
                "player_level": 1,
            },
        ]
    )
    sessions = pd.DataFrame(
        [
            # GP-00001: active in [2025-10-02..2025-10-15] AND active in [2025-10-16..2025-10-22] -> churn = 0
            {"session_id": "S1", "player_id": "GP-00001", "session_date": "2025-10-03 18:00:00", "session_duration": 30.0, "levels_completed": 2, "wins": 2, "losses": 1, "in_game_actions": 150},
            {"session_id": "S2", "player_id": "GP-00001", "session_date": "2025-10-12 20:00:00", "session_duration": 50.0, "levels_completed": 3, "wins": 3, "losses": 0, "in_game_actions": 250},
            {"session_id": "S3", "player_id": "GP-00001", "session_date": "2025-10-18 19:00:00", "session_duration": 999.0, "levels_completed": 50, "wins": 20, "losses": 0, "in_game_actions": 9999},
            # GP-00002: active in [2025-10-02..2025-10-15], NO session in [2025-10-16..2025-10-22] -> churn = 1
            {"session_id": "S4", "player_id": "GP-00002", "session_date": "2025-10-05 12:00:00", "session_duration": 20.0, "levels_completed": 1, "wins": 0, "losses": 2, "in_game_actions": 80},
            {"session_id": "S5", "player_id": "GP-00002", "session_date": "2025-10-25 12:00:00", "session_duration": 40.0, "levels_completed": 2, "wins": 1, "losses": 1, "in_game_actions": 120},
            # GP-00003: active on 2025-10-11, but excluded due to incomplete 14d observation window
            {"session_id": "S6", "player_id": "GP-00003", "session_date": "2025-10-11 15:00:00", "session_duration": 25.0, "levels_completed": 1, "wins": 1, "losses": 1, "in_game_actions": 100},
        ]
    )
    transactions = pd.DataFrame(
        [
            {"transaction_id": "T1", "player_id": "GP-00001", "transaction_date": "2025-10-12 20:05:00", "purchase_amount": 9.99, "purchase_category": "Cosmetic Skin"},
            # Future transaction inside prediction window (must NOT leak into features!)
            {"transaction_id": "T2", "player_id": "GP-00001", "transaction_date": "2025-10-18 19:10:00", "purchase_amount": 29.99, "purchase_category": "Expansion DLC"},
        ]
    )
    return players, sessions, transactions


def test_snapshot_windows_and_no_future_leakage() -> None:
    players, sessions, transactions = _mini_tables()
    snap = build_snapshot_features(players, sessions, transactions, snapshot_date="2025-10-15", include_label=True)

    # GP-00003 must be excluded because registration_date (2025-10-10) > 2025-10-02
    assert list(snap["player_id"]) == ["GP-00001", "GP-00002"]

    row1 = snap.loc[snap["player_id"] == "GP-00001"].iloc[0]
    row2 = snap.loc[snap["player_id"] == "GP-00002"].iloc[0]

    # Label checks: GP-00001 has session on 2025-10-18 (in [10-16, 10-22]) -> churn=0
    # GP-00002 next session is 2025-10-25 (outside [10-16, 10-22]) -> churn=1
    assert row1["churn"] == 0
    assert row2["churn"] == 1

    # Zero leakage checks: S3 (duration 999, levels 50) & T2 (29.99) occurred on 2025-10-18 > 2025-10-15
    assert row1["sessions_14d"] == 2
    assert row1["sessions_7d"] == 1
    assert row1["sessions_prior_7d"] == 1
    assert row1["total_session_duration_14d"] == pytest.approx(80.0)
    assert row1["levels_completed_14d"] == 5
    assert row1["estimated_level_at_t"] == 1 + 5
    assert row1["total_spend_14d"] == pytest.approx(9.99)
    assert row1["lifetime_spend_to_t"] == pytest.approx(9.99)
    assert row1["days_since_last_login"] == 3  # 2025-10-15 - 2025-10-12

    # Check all required model features exist with no NaNs
    assert not snap[ALL_FEATURES].isna().any().any()


def test_segmentation_assignments_are_mutually_exclusive() -> None:
    players, sessions, transactions = _mini_tables()
    snap = build_snapshot_features(players, sessions, transactions, snapshot_date="2025-10-15", include_label=True)
    segments = assign_player_segments(snap)
    assert len(segments) == len(snap)
    # GP-00002 last played 2025-10-05 -> days_since_last_login = 10 >= 6 -> At-Risk
    assert segments.iloc[1] == "At-Risk"


def test_sqlite_analytics_matches_pandas(tmp_path) -> None:
    p, s, t = generate_synthetic_dataset(n_players=400, seed=123, save_csv=False)
    p, s, t, report = validate_and_clean_data(p, s, t)
    assert report["clean_counts"]["players"] == 400
    db_file = build_sqlite_database(p, s, t, db_path=tmp_path / "test_gamepulse.db")
    checks = validate_sql_against_pandas(db_file, p, s, t)
    assert all(checks.values()), f"SQL vs Pandas mismatch: {checks}"
