"""Data validation, cleaning, and SQLite persistence for GamePulse."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_DB_PATH = PROCESSED_DATA_DIR / "gamepulse.db"

REQUIRED_COLUMNS = {
    "players": [
        "player_id",
        "registration_date",
        "player_region",
        "device_type",
        "acquisition_channel",
        "player_level",
    ],
    "game_sessions": [
        "session_id",
        "player_id",
        "session_date",
        "session_duration",
        "levels_completed",
        "wins",
        "losses",
        "in_game_actions",
    ],
    "player_transactions": [
        "transaction_id",
        "player_id",
        "transaction_date",
        "purchase_amount",
        "purchase_category",
    ],
}


def load_raw_tables(raw_dir: Path | str = RAW_DATA_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three raw CSV tables from `raw_dir`."""
    raw_path = Path(raw_dir)
    players = pd.read_csv(raw_path / "players.csv")
    sessions = pd.read_csv(raw_path / "game_sessions.csv")
    transactions = pd.read_csv(raw_path / "player_transactions.csv")
    return players, sessions, transactions


def validate_and_clean_data(
    players: pd.DataFrame,
    sessions: pd.DataFrame,
    transactions: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Validate schema, identifiers, dates, ranges, duplicates, and foreign keys."""
    for name, df in [("players", players), ("game_sessions", sessions), ("player_transactions", transactions)]:
        missing_cols = set(REQUIRED_COLUMNS[name]) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Table '{name}' is missing required columns: {sorted(missing_cols)}")

    report: Dict[str, Any] = {
        "raw_counts": {
            "players": int(len(players)),
            "game_sessions": int(len(sessions)),
            "player_transactions": int(len(transactions)),
        },
        "issues_removed": {},
    }

    p = players.copy()
    s = sessions.copy()
    t = transactions.copy()

    # Deduplicate on primary keys
    p_before = len(p)
    p = p.dropna(subset=["player_id", "registration_date"]).drop_duplicates(subset=["player_id"])
    report["issues_removed"]["players_dup_or_null_pk"] = int(p_before - len(p))

    s_before = len(s)
    s = s.dropna(subset=["session_id", "player_id", "session_date"]).drop_duplicates(subset=["session_id"])
    report["issues_removed"]["sessions_dup_or_null_pk"] = int(s_before - len(s))

    t_before = len(t)
    t = t.dropna(subset=["transaction_id", "player_id", "transaction_date"]).drop_duplicates(subset=["transaction_id"])
    report["issues_removed"]["transactions_dup_or_null_pk"] = int(t_before - len(t))

    # Parse dates
    p["registration_date"] = pd.to_datetime(p["registration_date"], errors="coerce")
    s["session_date"] = pd.to_datetime(s["session_date"], errors="coerce")
    t["transaction_date"] = pd.to_datetime(t["transaction_date"], errors="coerce")

    p = p.dropna(subset=["registration_date"])
    s = s.dropna(subset=["session_date"])
    t = t.dropna(subset=["transaction_date"])

    # Enforce referential integrity
    valid_players = set(p["player_id"])
    s_fk_before = len(s)
    s = s[s["player_id"].isin(valid_players)].copy()
    report["issues_removed"]["sessions_orphan_fk"] = int(s_fk_before - len(s))

    t_fk_before = len(t)
    t = t[t["player_id"].isin(valid_players)].copy()
    report["issues_removed"]["transactions_orphan_fk"] = int(t_fk_before - len(t))

    # Range checks
    s_range_before = len(s)
    s = s[
        (s["session_duration"] > 0)
        & (s["levels_completed"] >= 0)
        & (s["wins"] >= 0)
        & (s["losses"] >= 0)
        & (s["in_game_actions"] >= 0)
    ].copy()
    report["issues_removed"]["sessions_invalid_ranges"] = int(s_range_before - len(s))

    t_range_before = len(t)
    t = t[t["purchase_amount"] > 0].copy()
    report["issues_removed"]["transactions_invalid_ranges"] = int(t_range_before - len(t))

    # Date ordering: activity cannot occur before registration date
    reg_lookup = p.set_index("player_id")["registration_date"]
    s_reg = s["player_id"].map(reg_lookup)
    s_date_before = len(s)
    s = s[s["session_date"].dt.normalize() >= s_reg.dt.normalize()].copy()
    report["issues_removed"]["sessions_before_registration"] = int(s_date_before - len(s))

    t_reg = t["player_id"].map(reg_lookup)
    t_date_before = len(t)
    t = t[t["transaction_date"].dt.normalize() >= t_reg.dt.normalize()].copy()
    report["issues_removed"]["transactions_before_registration"] = int(t_date_before - len(t))

    # Standardize categoricals / dtypes
    p["player_level"] = p["player_level"].astype(int)
    s["levels_completed"] = s["levels_completed"].astype(int)
    s["wins"] = s["wins"].astype(int)
    s["losses"] = s["losses"].astype(int)
    s["in_game_actions"] = s["in_game_actions"].astype(int)
    s["session_duration"] = s["session_duration"].astype(float)
    t["purchase_amount"] = t["purchase_amount"].astype(float)

    report["clean_counts"] = {
        "players": int(len(p)),
        "game_sessions": int(len(s)),
        "player_transactions": int(len(t)),
    }
    report["missing_values"] = {
        "players": int(p.isna().sum().sum()),
        "game_sessions": int(s.isna().sum().sum()),
        "player_transactions": int(t.isna().sum().sum()),
    }
    report["date_ranges"] = {
        "registration_min": str(p["registration_date"].min().date()),
        "registration_max": str(p["registration_date"].max().date()),
        "session_min": str(s["session_date"].min()),
        "session_max": str(s["session_date"].max()),
        "transaction_min": str(t["transaction_date"].min()) if len(t) else None,
        "transaction_max": str(t["transaction_date"].max()) if len(t) else None,
    }

    return p, s, t, report


def build_sqlite_database(
    players: pd.DataFrame,
    sessions: pd.DataFrame,
    transactions: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Path:
    """Create a relational SQLite database with primary keys, foreign keys, and indexes."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    if db_file.exists():
        db_file.unlink()

    p_out = players.copy()
    p_out["registration_date"] = pd.to_datetime(p_out["registration_date"]).dt.strftime("%Y-%m-%d")

    s_out = sessions.copy()
    s_out["session_date"] = pd.to_datetime(s_out["session_date"]).dt.strftime("%Y-%m-%d %H:%M:%S")

    t_out = transactions.copy()
    t_out["transaction_date"] = pd.to_datetime(t_out["transaction_date"]).dt.strftime("%Y-%m-%d %H:%M:%S")

    with sqlite3.connect(db_file) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(
            """
            CREATE TABLE players (
                player_id TEXT PRIMARY KEY,
                registration_date TEXT NOT NULL,
                player_region TEXT NOT NULL,
                device_type TEXT NOT NULL,
                acquisition_channel TEXT NOT NULL,
                player_level INTEGER NOT NULL
            );

            CREATE TABLE game_sessions (
                session_id TEXT PRIMARY KEY,
                player_id TEXT NOT NULL,
                session_date TEXT NOT NULL,
                session_duration REAL NOT NULL,
                levels_completed INTEGER NOT NULL,
                wins INTEGER NOT NULL,
                losses INTEGER NOT NULL,
                in_game_actions INTEGER NOT NULL,
                FOREIGN KEY (player_id) REFERENCES players(player_id)
            );

            CREATE TABLE player_transactions (
                transaction_id TEXT PRIMARY KEY,
                player_id TEXT NOT NULL,
                transaction_date TEXT NOT NULL,
                purchase_amount REAL NOT NULL,
                purchase_category TEXT NOT NULL,
                FOREIGN KEY (player_id) REFERENCES players(player_id)
            );
            """
        )

        p_out.to_sql("players", conn, if_exists="append", index=False)
        s_out.to_sql("game_sessions", conn, if_exists="append", index=False)
        t_out.to_sql("player_transactions", conn, if_exists="append", index=False)

        conn.executescript(
            """
            CREATE INDEX idx_sessions_player_date ON game_sessions(player_id, session_date);
            CREATE INDEX idx_sessions_date ON game_sessions(session_date);
            CREATE INDEX idx_txn_player_date ON player_transactions(player_id, transaction_date);
            CREATE INDEX idx_players_reg_date ON players(registration_date);
            """
        )
        conn.commit()

    return db_file
