"""Model explainability using SHAP and permutation importance for GamePulse.

Note: Feature importance and SHAP contributions explain how the model forms
predictions; they represent statistical associations learned by the model and
do not establish causal relationships.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from src.feature_engineering import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def compute_permutation_importance(
    pipeline: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    scoring: str = "average_precision",
    n_repeats: int = 8,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance on raw input columns (aggregated at business-feature level)."""
    result = permutation_importance(
        pipeline,
        X[ALL_FEATURES],
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    df = pd.DataFrame(
        {
            "feature": ALL_FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)
    return df


def _extract_preprocessor_and_estimator(pipeline: Any) -> Tuple[Any, Any]:
    """Retrieve (preprocessor, estimator) from an sklearn or imblearn Pipeline."""
    if hasattr(pipeline, "named_steps"):
        preprocessor = pipeline.named_steps["preprocessor"]
        estimator = pipeline.named_steps["classifier"]
        return preprocessor, estimator
    raise ValueError("Expected a Pipeline with 'preprocessor' and 'classifier' steps.")


def _map_encoded_columns_to_raw(encoded_names: List[str]) -> List[str]:
    """Map ColumnTransformer output feature names back to original raw feature names."""
    mapped: List[str] = []
    for name in encoded_names:
        # ColumnTransformer prefixes: "num__<col>" or "cat__<col>_<category>"
        clean = name.split("__", 1)[-1]
        matched_raw = None
        if clean in NUMERIC_FEATURES:
            matched_raw = clean
        else:
            for cat_col in CATEGORICAL_FEATURES:
                if clean.startswith(f"{cat_col}_"):
                    matched_raw = cat_col
                    break
        mapped.append(matched_raw or clean)
    return mapped


def _normalize_shap_array(shap_values: Any) -> np.ndarray:
    """Extract 2D (n_samples, n_features) SHAP array for the positive class (churn=1)."""
    if hasattr(shap_values, "values"):
        vals = np.asarray(shap_values.values)
    elif isinstance(shap_values, list):
        vals = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
    else:
        vals = np.asarray(shap_values)

    if vals.ndim == 3:
        # shape (n_samples, n_features, 2) -> positive class index 1
        vals = vals[:, :, 1]
    return vals


def compute_shap_values_aggregated(
    pipeline: Any,
    X_background: pd.DataFrame,
    X_eval: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute SHAP values on transformed features and aggregate to raw feature names.

    Returns:
        - global_importance: DataFrame with ['feature', 'mean_abs_shap']
        - local_shap_df: DataFrame of shape (len(X_eval), len(ALL_FEATURES)) with signed SHAP values
    """
    preprocessor, estimator = _extract_preprocessor_and_estimator(pipeline)

    X_bg_t = preprocessor.transform(X_background[ALL_FEATURES])
    X_ev_t = preprocessor.transform(X_eval[ALL_FEATURES])

    if hasattr(X_bg_t, "toarray"):
        X_bg_t = X_bg_t.toarray()
    if hasattr(X_ev_t, "toarray"):
        X_ev_t = X_ev_t.toarray()

    encoded_names = list(preprocessor.get_feature_names_out())
    raw_map = _map_encoded_columns_to_raw(encoded_names)

    est_name = type(estimator).__name__.lower()
    if any(k in est_name for k in ["tree", "forest", "xgb", "gradientboosting", "histgradientboosting"]):
        try:
            explainer = shap.TreeExplainer(estimator, data=X_bg_t, model_output="probability")
            shap_raw = explainer.shap_values(X_ev_t, check_additivity=False)
        except Exception:
            explainer = shap.TreeExplainer(estimator)
            shap_raw = explainer.shap_values(X_ev_t, check_additivity=False)
    elif "logistic" in est_name:
        explainer = shap.LinearExplainer(estimator, X_bg_t)
        shap_raw = explainer.shap_values(X_ev_t)
    else:
        explainer = shap.Explainer(estimator.predict_proba, X_bg_t)
        shap_raw = explainer(X_ev_t)

    shap_2d = _normalize_shap_array(shap_raw)

    # Aggregate OHE dummy columns back to each raw feature by summing signed contributions
    agg_dict: Dict[str, np.ndarray] = {feat: np.zeros(len(X_eval), dtype=float) for feat in ALL_FEATURES}
    for col_idx, raw_feat in enumerate(raw_map):
        if raw_feat in agg_dict:
            agg_dict[raw_feat] += shap_2d[:, col_idx]

    local_shap_df = pd.DataFrame(agg_dict, index=X_eval.index)
    global_importance = pd.DataFrame(
        {
            "feature": ALL_FEATURES,
            "mean_abs_shap": [float(np.mean(np.abs(local_shap_df[f]))) for f in ALL_FEATURES],
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)

    return global_importance, local_shap_df


def explain_single_player(
    pipeline: Any,
    player_row: pd.DataFrame,
    X_background: pd.DataFrame,
    top_k: int = 8,
) -> pd.DataFrame:
    """Generate per-player SHAP feature contributions sorted by absolute impact."""
    _, local_shap_df = compute_shap_values_aggregated(
        pipeline=pipeline,
        X_background=X_background,
        X_eval=player_row.iloc[[0]],
    )
    contribs = local_shap_df.iloc[0]
    row_vals = player_row[ALL_FEATURES].iloc[0]

    explanation = pd.DataFrame(
        {
            "feature": ALL_FEATURES,
            "feature_value": [row_vals[f] for f in ALL_FEATURES],
            "shap_contribution": [float(contribs[f]) for f in ALL_FEATURES],
            "abs_impact": [float(abs(contribs[f])) for f in ALL_FEATURES],
        }
    )
    explanation["direction"] = np.where(
        explanation["shap_contribution"] >= 0,
        "Increases churn risk",
        "Supports retention",
    )
    return explanation.sort_values("abs_impact", ascending=False).head(top_k).reset_index(drop=True)
