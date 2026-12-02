"""Shared data loading, caching, styling, and auto-bootstrap helpers for the Streamlit app."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from src.data_generation import DEFAULT_N_PLAYERS, DEFAULT_SEED, RAW_DATA_DIR, generate_synthetic_dataset
from src.data_processing import PROCESSED_DATA_DIR, build_sqlite_database, load_raw_tables, validate_and_clean_data
from src.feature_engineering import build_multi_snapshot_dataset
from src.predict import load_model_bundle
from src.segmentation import assign_player_segments, generate_retention_hypotheses, summarize_segments
from src.sql_analytics import run_all_sql_analytics
from src.train import MODELS_DIR, train_and_evaluate_models

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CUSTOM_CSS = """
<style>
.disclaimer-banner {
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.12), rgba(99, 102, 241, 0.12));
    border-left: 4px solid #38BDF8;
    padding: 0.75rem 1rem;
    border-radius: 0.4rem;
    margin-bottom: 1rem;
    font-size: 0.9rem;
}
.hypothesis-card {
    background: rgba(17, 24, 39, 0.75);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 0.5rem;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
}
[data-testid="stMetricValue"] {
    font-size: 1.45rem !important;
    white-space: normal !important;
    overflow-wrap: break-word !important;
}
[data-testid="stMetricLabel"] {
    white-space: normal !important;
}
</style>
"""


def inject_shared_chrome(page_title: str, subtitle: str) -> None:
    """Apply consistent page header, custom CSS, and synthetic data disclaimer."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.title(page_title)
    st.caption(subtitle)
    st.markdown(
        '<div class="disclaimer-banner">'
        "<strong>Synthetic Data Disclaimer:</strong> GamePulse is an independent data science portfolio project. "
        "All player profiles, sessions, purchases, and churn figures are <strong>100% simulated</strong> and do not "
        "represent real players or Electronic Arts (EA) systems or customer outcomes."
        "</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Initializing GamePulse synthetic dataset and model artifacts...")
def ensure_artifacts_ready() -> bool:
    """Ensure raw, processed, SQLite, and trained model artifacts exist (supports zero-config cloud deploy)."""
    raw_players = RAW_DATA_DIR / "players.csv"
    snap_path = PROCESSED_DATA_DIR / "snapshots_features.parquet"
    db_path = PROCESSED_DATA_DIR / "gamepulse.db"
    model_path = MODELS_DIR / "best_model.joblib"
    eval_path = MODELS_DIR / "evaluation_summary.json"

    if not (raw_players.exists() and snap_path.exists() and db_path.exists()):
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        if not raw_players.exists():
            p_raw, s_raw, t_raw = generate_synthetic_dataset(
                n_players=DEFAULT_N_PLAYERS, seed=DEFAULT_SEED, output_dir=RAW_DATA_DIR, save_csv=True
            )
        else:
            p_raw, s_raw, t_raw = load_raw_tables(RAW_DATA_DIR)

        p, s, t, val_report = validate_and_clean_data(p_raw, s_raw, t_raw)
        (PROCESSED_DATA_DIR / "validation_report.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")
        build_sqlite_database(p, s, t, db_path=db_path)

        sql_res = run_all_sql_analytics(db_path)
        sql_dir = PROCESSED_DATA_DIR / "sql_outputs"
        sql_dir.mkdir(parents=True, exist_ok=True)
        for name, df in sql_res.items():
            df.to_csv(sql_dir / f"{name}.csv", index=False)

        snapshots = build_multi_snapshot_dataset(p, s, t)
        snapshots["segment"] = assign_player_segments(snapshots)
        snapshots.to_parquet(snap_path, index=False)

        test_snap = snapshots[snapshots["split"] == "test"].copy()
        seg_summary = summarize_segments(test_snap)
        hypotheses = generate_retention_hypotheses(seg_summary)
        seg_summary.to_csv(PROCESSED_DATA_DIR / "segment_summary.csv", index=False)
        (PROCESSED_DATA_DIR / "retention_hypotheses.json").write_text(json.dumps(hypotheses, indent=2), encoding="utf-8")

    if not (model_path.exists() and eval_path.exists()):
        snapshots = pd.read_parquet(snap_path)
        train_and_evaluate_models(snapshots, models_dir=MODELS_DIR, random_state=DEFAULT_SEED)

    return True


@st.cache_data(show_spinner=False)
def load_snapshots() -> pd.DataFrame:
    ensure_artifacts_ready()
    return pd.read_parquet(PROCESSED_DATA_DIR / "snapshots_features.parquet")


@st.cache_data(show_spinner=False)
def load_players_table() -> pd.DataFrame:
    ensure_artifacts_ready()
    return pd.read_csv(RAW_DATA_DIR / "players.csv")


@st.cache_data(show_spinner=False)
def load_sql_output(name: str) -> pd.DataFrame:
    ensure_artifacts_ready()
    return pd.read_csv(PROCESSED_DATA_DIR / "sql_outputs" / f"{name}.csv")


@st.cache_data(show_spinner=False)
def load_evaluation_summary() -> Dict[str, Any]:
    ensure_artifacts_ready()
    return json.loads((MODELS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_retention_hypotheses() -> list[Dict[str, str]]:
    ensure_artifacts_ready()
    return json.loads((PROCESSED_DATA_DIR / "retention_hypotheses.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_model_bundle() -> Dict[str, Any]:
    ensure_artifacts_ready()
    return load_model_bundle(MODELS_DIR / "best_model.joblib")


def query_player_activity_from_sqlite(player_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Query a single fictional player's profile, sessions, and transactions from SQLite."""
    ensure_artifacts_ready()
    db_path = PROCESSED_DATA_DIR / "gamepulse.db"
    with sqlite3.connect(db_path) as conn:
        profile = pd.read_sql_query("SELECT * FROM players WHERE player_id = ?", conn, params=(player_id,))
        sessions = pd.read_sql_query(
            "SELECT * FROM game_sessions WHERE player_id = ? ORDER BY session_date DESC",
            conn,
            params=(player_id,),
        )
        txns = pd.read_sql_query(
            "SELECT * FROM player_transactions WHERE player_id = ? ORDER BY transaction_date DESC",
            conn,
            params=(player_id,),
        )
    return profile, sessions, txns
