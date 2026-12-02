"""Inference, risk banding, and strict batch CSV validation for GamePulse."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"

RISK_BAND_DESCRIPTION = {
    "Low Risk": "Predicted churn probability < 0.35",
    "Moderate Risk": "Predicted churn probability >= 0.35 and < 0.60",
    "High Risk": "Predicted churn probability >= 0.60",
}

NON_NEGATIVE_NUMERIC_COLS = [
    "sessions_7d",
    "sessions_prior_7d",
    "sessions_14d",
    "active_days_14d",
    "avg_session_duration_14d",
    "total_session_duration_14d",
    "std_session_duration_14d",
    "days_since_last_login",
    "levels_completed_14d",
    "avg_levels_per_session_14d",
    "total_wins_14d",
    "total_losses_14d",
    "in_game_actions_14d",
    "actions_per_minute_14d",
    "purchase_frequency_14d",
    "total_spend_14d",
    "lifetime_spend_to_t",
    "account_tenure_days",
    "estimated_level_at_t",
]


def load_model_bundle(model_path: Path | str = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Load serialized model bundle from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at '{path}'. Run training pipeline first.")
    return joblib.load(path)


def assign_risk_band(prob: float) -> str:
    """Map predicted churn probability in [0, 1] to a documented risk band."""
    if prob < 0.35:
        return "Low Risk"
    if prob < 0.60:
        return "Moderate Risk"
    return "High Risk"


def validate_prediction_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str], pd.DataFrame]:
    """Validate uploaded batch prediction DataFrame and return helpful error messages."""
    errors: List[str] = []
    if df is None or len(df) == 0:
        return False, ["Uploaded dataset is empty. Provide at least one player record."], pd.DataFrame()

    missing_cols = [col for col in ALL_FEATURES if col not in df.columns]
    if missing_cols:
        errors.append(
            f"Missing {len(missing_cols)} required feature column(s): {', '.join(missing_cols)}"
        )
        return False, errors, pd.DataFrame()

    clean = df.copy()

    # Validate numeric features
    for col in NUMERIC_FEATURES:
        coerced = pd.to_numeric(clean[col], errors="coerce")
        n_bad = int(coerced.isna().sum())
        if n_bad > 0:
            errors.append(f"Column '{col}' contains {n_bad} missing or non-numeric value(s).")
        elif np.isinf(coerced).any():
            errors.append(f"Column '{col}' contains infinite value(s).")
        else:
            clean[col] = coerced

    if not errors:
        for col in NON_NEGATIVE_NUMERIC_COLS:
            if (clean[col] < 0).any():
                errors.append(f"Column '{col}' must be non-negative (>= 0).")

        if ((clean["win_rate_14d"] < 0) | (clean["win_rate_14d"] > 1)).any():
            errors.append("Column 'win_rate_14d' must fall between 0.0 and 1.0.")

        if ((clean["weekend_session_share_14d"] < 0) | (clean["weekend_session_share_14d"] > 1)).any():
            errors.append("Column 'weekend_session_share_14d' must fall between 0.0 and 1.0.")

    # Validate categorical features
    for col in CATEGORICAL_FEATURES:
        if clean[col].isna().any() or (clean[col].astype(str).str.strip() == "").any():
            errors.append(f"Categorical column '{col}' contains missing or blank value(s).")
        else:
            clean[col] = clean[col].astype(str).str.strip()

    return len(errors) == 0, errors, clean


def predict_churn_batch(df: pd.DataFrame, model_bundle: Dict[str, Any]) -> pd.DataFrame:
    """Validate engineered features and generate churn probabilities, flags, and risk bands."""
    is_valid, errors, clean = validate_prediction_dataframe(df)
    if not is_valid:
        raise ValueError("Batch prediction validation failed: " + " | ".join(errors))

    pipeline = model_bundle["pipeline"]
    threshold = float(model_bundle["threshold"])

    probs = np.clip(pipeline.predict_proba(clean[ALL_FEATURES])[:, 1], 0.0, 1.0)
    preds = (probs >= threshold).astype(int)
    bands = [assign_risk_band(float(p)) for p in probs]

    result = clean.copy()
    result["churn_probability"] = np.round(probs, 4)
    result["predicted_churn"] = preds
    result["risk_band"] = bands
    return result
