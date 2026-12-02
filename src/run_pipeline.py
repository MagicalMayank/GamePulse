"""End-to-end reproducible GamePulse pipeline runner.

Executes:
1. Synthetic data generation (10,000 players, 100,000+ sessions)
2. Data validation & cleaning
3. SQLite database creation & SQL analytics + Pandas cross-validation
4. Leakage-free multi-snapshot feature engineering & rule-based segmentation
5. Model training, class-imbalance comparison, threshold tuning, calibration, and SHAP/permutation explainability
6. Persisting lightweight dashboard-ready processed artifacts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.data_generation import DEFAULT_N_PLAYERS, DEFAULT_SEED, RAW_DATA_DIR, generate_synthetic_dataset
from src.data_processing import PROCESSED_DATA_DIR, build_sqlite_database, validate_and_clean_data
from src.feature_engineering import build_multi_snapshot_dataset
from src.segmentation import assign_player_segments, generate_retention_hypotheses, summarize_segments
from src.sql_analytics import run_all_sql_analytics, validate_sql_against_pandas
from src.train import MODELS_DIR, train_and_evaluate_models


def run_full_pipeline(
    n_players: int = DEFAULT_N_PLAYERS,
    seed: int = DEFAULT_SEED,
    raw_dir: Path | str = RAW_DATA_DIR,
    processed_dir: Path | str = PROCESSED_DATA_DIR,
    models_dir: Path | str = MODELS_DIR,
) -> Dict[str, Any]:
    """Run the complete GamePulse data, SQL, feature, and ML training pipeline."""
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)

    # 1. Generate raw tables
    players_raw, sessions_raw, transactions_raw = generate_synthetic_dataset(
        n_players=n_players,
        seed=seed,
        output_dir=raw_path,
        save_csv=True,
    )

    # 2. Validate & clean
    players, sessions, transactions, val_report = validate_and_clean_data(
        players_raw, sessions_raw, transactions_raw
    )
    (proc_path / "validation_report.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")

    # 3. Build SQLite DB & execute SQL analytics
    db_path = build_sqlite_database(players, sessions, transactions, db_path=proc_path / "gamepulse.db")
    sql_results = run_all_sql_analytics(db_path)
    sql_checks = validate_sql_against_pandas(db_path, players, sessions, transactions)
    (proc_path / "sql_validation.json").write_text(json.dumps(sql_checks, indent=2), encoding="utf-8")

    sql_out_dir = proc_path / "sql_outputs"
    sql_out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in sql_results.items():
        df.to_csv(sql_out_dir / f"{name}.csv", index=False)

    # 4. Feature engineering & segmentation
    snapshots_df = build_multi_snapshot_dataset(players, sessions, transactions)
    snapshots_df["segment"] = assign_player_segments(snapshots_df)
    snapshots_df.to_parquet(proc_path / "snapshots_features.parquet", index=False)

    test_snap = snapshots_df[snapshots_df["split"] == "test"].copy()
    seg_summary = summarize_segments(test_snap)
    hypotheses = generate_retention_hypotheses(seg_summary)
    seg_summary.to_csv(proc_path / "segment_summary.csv", index=False)
    (proc_path / "retention_hypotheses.json").write_text(json.dumps(hypotheses, indent=2), encoding="utf-8")

    # 5. Model training & evaluation
    eval_summary = train_and_evaluate_models(snapshots_df, models_dir=models_dir, random_state=seed)

    return {
        "validation_report": val_report,
        "sql_checks": sql_checks,
        "snapshot_rows": int(len(snapshots_df)),
        "best_model": eval_summary["best_model_name"],
        "best_threshold": eval_summary["best_threshold"],
        "evaluation_summary": eval_summary,
    }


def main() -> None:
    result = run_full_pipeline()
    print("Pipeline completed successfully.")
    print("Validation clean counts:", result["validation_report"]["clean_counts"])
    print("SQL cross-validation:", result["sql_checks"])
    print("Best model (by Validation PR-AUC):", result["best_model"], "Threshold:", result["best_threshold"])
    for m in result["evaluation_summary"]["models"]:
        t = m["test"]
        print(
            f"  {m['model_name']:35s} | PR-AUC={t['pr_auc']:.4f} | ROC-AUC={t['roc_auc']:.4f} "
            f"| F1={t['f1']:.4f} | P={t['precision']:.4f} | R={t['recall']:.4f} | Brier={t['brier_score']:.4f}"
        )


if __name__ == "__main__":
    main()
