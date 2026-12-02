"""Model training, class-imbalance comparison, threshold tuning, and evaluation for GamePulse."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.evaluate import compute_classification_metrics, find_optimal_threshold
from src.explainability import compute_permutation_importance, compute_shap_values_aggregated
from src.feature_engineering import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, SNAPSHOT_SPLITS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_VERSION = "1.0.0"


def build_preprocessor() -> ColumnTransformer:
    """Create leakage-safe preprocessing ColumnTransformer (fit only on train folds)."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_candidate_models(neg_pos_ratio: float, random_state: int = 42) -> Dict[str, Tuple[Any, str]]:
    """Define candidate model pipelines across algorithms and imbalance strategies."""
    candidates: Dict[str, Tuple[Any, str]] = {}

    def _std_pipe(clf: Any) -> Pipeline:
        return Pipeline(steps=[("preprocessor", build_preprocessor()), ("classifier", clf)])

    def _smote_pipe(clf: Any) -> ImbPipeline:
        return ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(random_state=random_state)),
                ("classifier", clf),
            ]
        )

    candidates["Logistic Regression (Unweighted)"] = (
        _std_pipe(LogisticRegression(max_iter=1000, random_state=random_state)),
        "Unweighted",
    )
    candidates["Logistic Regression (Weighted)"] = (
        _std_pipe(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        "Class Weighting",
    )
    candidates["Logistic Regression (SMOTE)"] = (
        _smote_pipe(LogisticRegression(max_iter=1000, random_state=random_state)),
        "SMOTE (Train Only)",
    )
    candidates["Decision Tree (Weighted)"] = (
        _std_pipe(
            DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=40,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "Class Weighting",
    )
    candidates["Random Forest (Weighted)"] = (
        _std_pipe(
            RandomForestClassifier(
                n_estimators=220,
                max_depth=10,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=1,
            )
        ),
        "Class Weighting",
    )
    candidates["Random Forest (SMOTE)"] = (
        _smote_pipe(
            RandomForestClassifier(
                n_estimators=220,
                max_depth=10,
                min_samples_leaf=20,
                random_state=random_state,
                n_jobs=1,
            )
        ),
        "SMOTE (Train Only)",
    )
    candidates["HistGradientBoosting (Weighted)"] = (
        _std_pipe(
            HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=5,
                learning_rate=0.06,
                min_samples_leaf=30,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "Class Weighting",
    )
    candidates["XGBoost (Unweighted)"] = (
        _std_pipe(
            XGBClassifier(
                n_estimators=220,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
            )
        ),
        "Unweighted",
    )
    candidates["XGBoost (Weighted)"] = (
        _std_pipe(
            XGBClassifier(
                n_estimators=220,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=neg_pos_ratio,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
            )
        ),
        "Class Weighting",
    )

    return candidates


def train_and_evaluate_models(
    snapshots_df: pd.DataFrame,
    models_dir: Path | str = MODELS_DIR,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train all candidate models, tune thresholds on validation, and evaluate on test."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = snapshots_df[snapshots_df["split"] == "train"].reset_index(drop=True)
    val_df = snapshots_df[snapshots_df["split"] == "validation"].reset_index(drop=True)
    test_df = snapshots_df[snapshots_df["split"] == "test"].reset_index(drop=True)

    X_train, y_train = train_df[ALL_FEATURES], train_df["churn"].to_numpy()
    X_val, y_val = val_df[ALL_FEATURES], val_df["churn"].to_numpy()
    X_test, y_test = test_df[ALL_FEATURES], test_df["churn"].to_numpy()

    pos_count = max(int(np.sum(y_train == 1)), 1)
    neg_count = max(int(np.sum(y_train == 0)), 1)
    neg_pos_ratio = float(neg_count / pos_count)

    candidates = build_candidate_models(neg_pos_ratio=neg_pos_ratio, random_state=random_state)

    model_results: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Any] = {}
    val_thresholds: Dict[str, float] = {}

    for name, (pipeline, imbalance_strategy) in candidates.items():
        pipeline.fit(X_train, y_train)
        val_prob = pipeline.predict_proba(X_val)[:, 1]
        opt_thresh, val_opt_f1 = find_optimal_threshold(y_val, val_prob, metric="f1")
        val_metrics = compute_classification_metrics(y_val, val_prob, threshold=opt_thresh, include_curves=False)

        test_prob = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = compute_classification_metrics(y_test, test_prob, threshold=opt_thresh, include_curves=True)

        fitted_pipelines[name] = pipeline
        val_thresholds[name] = opt_thresh

        model_results.append(
            {
                "model_name": name,
                "imbalance_strategy": imbalance_strategy,
                "selected_threshold": opt_thresh,
                "validation": {
                    "pr_auc": val_metrics["pr_auc"],
                    "roc_auc": val_metrics["roc_auc"],
                    "f1": val_opt_f1,
                    "precision": val_metrics["precision"],
                    "recall": val_metrics["recall"],
                    "brier_score": val_metrics["brier_score"],
                },
                "test": test_metrics,
            }
        )

    # Select best model strictly using validation PR-AUC (primary) and validation ROC-AUC (tiebreaker)
    best_entry = max(
        model_results,
        key=lambda r: (r["validation"]["pr_auc"], r["validation"]["roc_auc"]),
    )
    best_name = best_entry["model_name"]
    best_pipeline = fitted_pipelines[best_name]
    best_threshold = val_thresholds[best_name]

    # Explainability on held-out test set for best model
    bg_sample = X_train.sample(n=min(200, len(X_train)), random_state=random_state).reset_index(drop=True)
    eval_sample = X_test.sample(n=min(600, len(X_test)), random_state=random_state).reset_index(drop=True)

    perm_importance_df = compute_permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=8,
        random_state=random_state,
    )
    shap_global_df, _ = compute_shap_values_aggregated(best_pipeline, bg_sample, eval_sample)

    model_bundle = {
        "model_name": best_name,
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pipeline": best_pipeline,
        "threshold": best_threshold,
        "features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "background_sample": bg_sample,
        "train_snapshots": [k for k, v in SNAPSHOT_SPLITS.items() if v == "train"],
        "validation_snapshot": [k for k, v in SNAPSHOT_SPLITS.items() if v == "validation"][0],
        "test_snapshot": [k for k, v in SNAPSHOT_SPLITS.items() if v == "test"][0],
    }

    joblib.dump(model_bundle, out_dir / "best_model.joblib", compress=3)

    summary = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": model_bundle["trained_at_utc"],
        "best_model_name": best_name,
        "best_threshold": best_threshold,
        "selection_criterion": "Validation PR-AUC (Average Precision), threshold tuned on Validation F1",
        "target_definition": "churn = 1 if 0 sessions in [t+1, t+7] after 14-day observation [t-13, t]",
        "splits": {
            "train": {
                "snapshots": model_bundle["train_snapshots"],
                "rows": int(len(train_df)),
                "churn_rate": float(np.mean(y_train)),
            },
            "validation": {
                "snapshot": model_bundle["validation_snapshot"],
                "rows": int(len(val_df)),
                "churn_rate": float(np.mean(y_val)),
            },
            "test": {
                "snapshot": model_bundle["test_snapshot"],
                "prediction_window": "2025-12-15 to 2025-12-21",
                "rows": int(len(test_df)),
                "churn_rate": float(np.mean(y_test)),
            },
        },
        "models": model_results,
        "explainability": {
            "permutation_importance": perm_importance_df.to_dict(orient="records"),
            "shap_global_importance": shap_global_df.to_dict(orient="records"),
        },
    }

    (out_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
