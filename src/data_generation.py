"""Reproducible synthetic dataset generator for GamePulse.

Generates three related tables (`players`, `game_sessions`, `player_transactions`)
using a stochastic daily engagement and hazard process with realistic seasonality,
progression friction, and non-deterministic churn dynamics.

Disclaimer: All generated records are purely synthetic and fictional.
They do not represent real players or Electronic Arts (EA) data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

SIM_START = pd.Timestamp("2025-09-01")
SIM_END = pd.Timestamp("2025-12-29")  # 120 calendar days
DEFAULT_N_PLAYERS = 10_000
DEFAULT_SEED = 42

REGIONS = ["North America", "Europe", "Asia-Pacific", "Latin America"]
REGION_WEIGHTS = [0.36, 0.30, 0.24, 0.10]

DEVICES = ["PC", "Console", "Mobile"]
DEVICE_WEIGHTS = [0.40, 0.35, 0.25]

CHANNELS = ["Organic", "Social Media", "Paid Search", "Creator Referral", "Platform Store"]
CHANNEL_WEIGHTS = [0.32, 0.22, 0.20, 0.16, 0.10]

PURCHASE_CATALOG = [
    ("Cosmetic Skin", 9.99, 0.36),
    ("Currency Pack", 4.99, 0.26),
    ("Battle Pass", 14.99, 0.20),
    ("Starter Bundle", 2.99, 0.10),
    ("Expansion DLC", 29.99, 0.08),
]


def _generate_players(n_players: int, rng: np.random.Generator) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generate the fictional `players` table along with latent archetype indices."""
    player_ids = [f"GP-{i:05d}" for i in range(1, n_players + 1)]

    # ~42% registered before SIM_START (veterans), ~58% registered during SIM_START..2025-12-14
    n_pre = int(n_players * 0.42)
    n_in = n_players - n_pre

    pre_offsets = rng.integers(1, 61, size=n_pre)  # 2025-07-03 .. 2025-08-31
    pre_dates = np.array([SIM_START - pd.Timedelta(days=int(d)) for d in pre_offsets], dtype="datetime64[ns]")

    in_offsets = rng.integers(0, 105, size=n_in)  # 2025-09-01 .. 2025-12-14
    in_dates = np.array([SIM_START + pd.Timedelta(days=int(d)) for d in in_offsets], dtype="datetime64[ns]")

    reg_dates = np.concatenate([pre_dates, in_dates])
    perm = rng.permutation(n_players)
    reg_dates = reg_dates[perm]

    regions = rng.choice(REGIONS, size=n_players, p=REGION_WEIGHTS)
    devices = rng.choice(DEVICES, size=n_players, p=DEVICE_WEIGHTS)
    channels = rng.choice(CHANNELS, size=n_players, p=CHANNEL_WEIGHTS)

    # Static profile level at simulation start (1 for new registrants, 2..25 for pre-existing)
    is_veteran = pd.to_datetime(reg_dates) < SIM_START
    player_levels = np.where(is_veteran, rng.integers(2, 26, size=n_players), 1)

    # Latent behavioral archetypes: 0=Hardcore, 1=Regular, 2=Casual, 3=EarlyDropper
    archetypes = rng.choice([0, 1, 2, 3], size=n_players, p=[0.18, 0.34, 0.30, 0.18])

    # Slight realistic correlation with channel (Organic/Creator slightly stickier, Paid Search slightly higher drop)
    paid_mask = channels == "Paid Search"
    flip_drop = paid_mask & (rng.random(n_players) < 0.12) & (archetypes == 1)
    archetypes[flip_drop] = 3

    creator_mask = (channels == "Creator Referral") | (channels == "Organic")
    flip_up = creator_mask & (rng.random(n_players) < 0.10) & (archetypes == 3)
    archetypes[flip_up] = 2

    players_df = pd.DataFrame(
        {
            "player_id": player_ids,
            "registration_date": pd.to_datetime(reg_dates).strftime("%Y-%m-%d"),
            "player_region": regions,
            "device_type": devices,
            "acquisition_channel": channels,
            "player_level": player_levels.astype(int),
        }
    )
    return players_df, archetypes


def generate_synthetic_dataset(
    n_players: int = DEFAULT_N_PLAYERS,
    seed: int = DEFAULT_SEED,
    output_dir: Path | str | None = RAW_DATA_DIR,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate `players`, `game_sessions`, and `player_transactions` DataFrames.

    Uses vectorized daily simulation across 120 calendar days so generating
    10,000 players and 100,000+ sessions completes in a few seconds.
    """
    rng = np.random.default_rng(seed)
    players_df, archetypes = _generate_players(n_players, rng)

    dates = pd.date_range(SIM_START, SIM_END, freq="D")
    n_days = len(dates)
    reg_dt = pd.to_datetime(players_df["registration_date"]).to_numpy()
    devices = players_df["device_type"].to_numpy()

    # Archetype parameters: base daily play probability, mean duration, decay rate, wake probability
    base_play_prob = np.array([0.66, 0.42, 0.22, 0.16])[archetypes]
    base_dur_mean = np.array([58.0, 40.0, 26.0, 20.0])[archetypes]
    daily_hazard_base = np.array([0.004, 0.008, 0.015, 0.032])[archetypes]
    wake_prob = np.array([0.055, 0.035, 0.022, 0.010])[archetypes]
    base_skill = np.array([0.58, 0.52, 0.47, 0.42])[archetypes] + rng.normal(0.0, 0.05, size=n_players)
    base_skill = np.clip(base_skill, 0.25, 0.78)

    # Device adjustments
    dur_mult = np.where(devices == "Mobile", 0.72, np.where(devices == "Console", 1.05, 1.15))
    freq_mult = np.where(devices == "Mobile", 1.12, np.where(devices == "PC", 1.02, 0.96))

    # Player-level unobserved heterogeneity
    engagement_latent = np.clip(rng.normal(1.0, 0.18, size=n_players), 0.55, 1.55)
    spend_propensity = np.array([0.042, 0.024, 0.011, 0.005])[archetypes] * rng.lognormal(0.0, 0.5, size=n_players)

    # State tracking across days
    is_dormant = np.zeros(n_players, dtype=bool)
    days_since_last_play = np.full(n_players, 2.0)
    recent_loss_streak = np.zeros(n_players, dtype=float)

    session_player_idx = []
    session_day_idx = []
    session_counts_list = []

    # Game content update boost window around 2025-11-14 .. 2025-11-24
    update_day_start = (pd.Timestamp("2025-11-14") - SIM_START).days
    update_day_end = (pd.Timestamp("2025-11-24") - SIM_START).days

    for d_idx, current_date in enumerate(dates):
        eligible = reg_dt <= np.datetime64(current_date)
        is_new_today = reg_dt == np.datetime64(current_date)
        days_since_reg = np.maximum(0, (np.datetime64(current_date) - reg_dt).astype("timedelta64[D]").astype(int))

        is_weekend = current_date.day_of_week >= 4  # Fri-Sun
        weekend_mult = 1.22 if is_weekend else 0.94
        update_mult = 1.14 if update_day_start <= d_idx <= update_day_end else 1.0

        # Mean-reverting random shock to engagement
        engagement_latent = np.clip(
            0.94 * engagement_latent + 0.06 * 1.0 + rng.normal(0.0, 0.055, size=n_players),
            0.40,
            1.65,
        )

        # Dormancy transition (non-deterministic, depends on multiple behavioral & stochastic signals)
        inactivity_pressure = np.clip((days_since_last_play - 2.0) * 0.0022, 0.0, 0.035)
        frustration_pressure = np.clip(recent_loss_streak * 0.0045, 0.0, 0.025)
        tenure_relief = np.where(days_since_reg > 30, 0.85, 1.15)
        p_go_dormant = np.clip(
            (daily_hazard_base * tenure_relief + inactivity_pressure + frustration_pressure) / np.sqrt(engagement_latent),
            0.001,
            0.18,
        )

        newly_dormant = eligible & (~is_dormant) & (days_since_reg >= 2) & (rng.random(n_players) < p_go_dormant)
        woke_up = eligible & is_dormant & (rng.random(n_players) < wake_prob * weekend_mult * update_mult)
        is_dormant = (is_dormant | newly_dormant) & (~woke_up)

        # Daily play probability
        p_play = np.clip(
            base_play_prob * freq_mult * engagement_latent * weekend_mult * update_mult,
            0.02,
            0.92,
        )
        p_play = np.where(is_dormant, 0.015 * update_mult, p_play)
        p_play = np.where(is_new_today, 0.90, p_play)  # Most players play on registration day
        p_play = np.where(eligible, p_play, 0.0)

        played_today = rng.random(n_players) < p_play
        n_sessions_today = np.where(
            played_today,
            1 + rng.poisson(np.where(archetypes == 0, 0.55, np.where(archetypes == 1, 0.25, 0.08))),
            0,
        )
        n_sessions_today = np.clip(n_sessions_today, 0, 4)

        active_idx = np.where(n_sessions_today > 0)[0]
        if len(active_idx) > 0:
            session_player_idx.append(active_idx)
            session_day_idx.append(np.full(len(active_idx), d_idx, dtype=int))
            session_counts_list.append(n_sessions_today[active_idx])

        # Update days since last play & simple frustration proxy
        days_since_last_play = np.where(played_today, 0.0, days_since_last_play + 1.0)
        daily_win_draw = rng.random(n_players) < base_skill
        recent_loss_streak = np.where(
            played_today,
            np.where(daily_win_draw, np.maximum(0.0, recent_loss_streak - 1.0), recent_loss_streak + 0.8),
            recent_loss_streak * 0.92,
        )

    # Expand player-day events into individual session rows
    all_p_idx = np.concatenate(session_player_idx)
    all_d_idx = np.concatenate(session_day_idx)
    all_counts = np.concatenate(session_counts_list)

    p_rep = np.repeat(all_p_idx, all_counts)
    d_rep = np.repeat(all_d_idx, all_counts)
    n_sessions = len(p_rep)

    # Sort chronologically by day then player
    order = np.lexsort((p_rep, d_rep))
    p_rep = p_rep[order]
    d_rep = d_rep[order]

    # Session timestamps (realistic evening-peaked hours)
    hour_probs = np.array(
        [0.02, 0.01, 0.01, 0.01, 0.01, 0.02, 0.03, 0.04, 0.05, 0.05, 0.05, 0.05,
         0.06, 0.06, 0.06, 0.06, 0.07, 0.08, 0.09, 0.10, 0.09, 0.07, 0.05, 0.03]
    )
    hour_probs = hour_probs / hour_probs.sum()
    hours = rng.choice(24, size=n_sessions, p=hour_probs)
    minutes = rng.integers(0, 60, size=n_sessions)
    seconds = rng.integers(0, 60, size=n_sessions)

    base_dates = pd.to_datetime(dates[d_rep])
    session_timestamps = base_dates + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m") + pd.to_timedelta(seconds, unit="s")

    # Session attributes
    expected_dur = base_dur_mean[archetypes[p_rep]] * dur_mult[p_rep]
    session_duration = np.round(
        np.clip(rng.gamma(shape=2.6, scale=expected_dur / 2.6, size=n_sessions), 5.0, 240.0),
        1,
    )

    matches = np.maximum(1, np.round(session_duration / 11.5 + rng.normal(0.0, 0.8, size=n_sessions)).astype(int))
    win_probs = np.clip(base_skill[p_rep] + rng.normal(0.0, 0.08, size=n_sessions), 0.1, 0.9)
    wins = rng.binomial(matches, win_probs)
    losses = matches - wins

    # Levels completed correlates with duration & wins
    level_rate = np.clip(session_duration / 28.0 + wins * 0.18, 0.1, 8.0)
    levels_completed = np.clip(rng.poisson(level_rate), 0, 12)

    actions_per_min = rng.uniform(4.5, 13.5, size=n_sessions) * np.where(devices[p_rep] == "PC", 1.15, 0.95)
    in_game_actions = np.maximum(10, np.round(session_duration * actions_per_min).astype(int))

    player_id_arr = players_df["player_id"].to_numpy()
    sessions_df = pd.DataFrame(
        {
            "session_id": [f"SES-{i:07d}" for i in range(1, n_sessions + 1)],
            "player_id": player_id_arr[p_rep],
            "session_date": session_timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "session_duration": session_duration,
            "levels_completed": levels_completed.astype(int),
            "wins": wins.astype(int),
            "losses": losses.astype(int),
            "in_game_actions": in_game_actions.astype(int),
        }
    )

    # Generate transactions on subset of active sessions
    txn_prob = np.clip(spend_propensity[p_rep] * (0.7 + 0.6 * (session_duration / 45.0)), 0.001, 0.18)
    txn_mask = rng.random(n_sessions) < txn_prob
    txn_indices = np.where(txn_mask)[0]
    n_txns = len(txn_indices)

    cats = [c[0] for c in PURCHASE_CATALOG]
    prices = {c[0]: c[1] for c in PURCHASE_CATALOG}
    cat_probs = [c[2] for c in PURCHASE_CATALOG]

    chosen_cats = rng.choice(cats, size=n_txns, p=cat_probs)
    chosen_amounts = np.array([prices[c] for c in chosen_cats], dtype=float)
    txn_timestamps = session_timestamps[txn_indices] + pd.to_timedelta(rng.integers(1, 20, size=n_txns), unit="m")

    transactions_df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{i:07d}" for i in range(1, n_txns + 1)],
            "player_id": player_id_arr[p_rep[txn_indices]],
            "transaction_date": txn_timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "purchase_amount": chosen_amounts,
            "purchase_category": chosen_cats,
        }
    )

    if save_csv and output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        players_df.to_csv(out_path / "players.csv", index=False)
        sessions_df.to_csv(out_path / "game_sessions.csv", index=False)
        transactions_df.to_csv(out_path / "player_transactions.csv", index=False)

    return players_df, sessions_df, transactions_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic GamePulse dataset.")
    parser.add_argument("--n-players", type=int, default=DEFAULT_N_PLAYERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=str, default=str(RAW_DATA_DIR))
    args = parser.parse_args()

    players_df, sessions_df, transactions_df = generate_synthetic_dataset(
        n_players=args.n_players,
        seed=args.seed,
        output_dir=args.output_dir,
        save_csv=True,
    )
    print(f"Generated {len(players_df):,} players, {len(sessions_df):,} sessions, {len(transactions_df):,} transactions.")


if __name__ == "__main__":
    main()
