"""Automated tests for model training, prediction outputs, CSV validation, and explainability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generation import generate_synthetic_dataset
from src.data_processing import validate_and_clean_data
from src.explainability import explain_single_player
from src.feature_engineering import ALL_FEATURES, build_multi_snapshot_dataset
from src.predict import assign_risk_band, predict_churn_batch, validate_prediction_dataframe
from src.train import train_and_evaluate_models


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("models")
    p, s, t = generate_synthetic_dataset(n_players=800, seed=99, save_csv=False)
    p, s, t, _ = validate_and_clean_data(p, s, t)
    snaps = build_multi_snapshot_dataset(p, s, t)
    summary = train_and_evaluate_models(snaps, models_dir=tmp_dir, random_state=99)
    from src.predict import load_model_bundle

    bundle = load_model_bundle(tmp_dir / "best_model.joblib")
    test_df = snaps[snaps["split"] == "test"].reset_index(drop=True)
    return bundle, summary, test_df


def test_trained_model_bundle_and_metrics(trained_artifacts) -> None:
    bundle, summary, _ = trained_artifacts
    assert "pipeline" in bundle
    assert 0.0 < bundle["threshold"] < 1.0
    assert len(summary["models"]) >= 4
    for entry in summary["models"]:
        test_m = entry["test"]
        assert 0.0 <= test_m["roc_auc"] <= 1.0
        assert 0.0 <= test_m["pr_auc"] <= 1.0
        assert 0.0 <= test_m["brier_score"] <= 1.0


def test_batch_prediction_outputs_and_risk_bands(trained_artifacts) -> None:
    bundle, _, test_df = trained_artifacts
    sample = test_df.head(25)[["player_id"] + ALL_FEATURES].copy()
    preds = predict_churn_batch(sample, bundle)

    assert len(preds) == 25
    assert ((preds["churn_probability"] >= 0.0) & (preds["churn_probability"] <= 1.0)).all()
    assert set(preds["predicted_churn"].unique()).issubset({0, 1})
    assert set(preds["risk_band"].unique()).issubset({"Low Risk", "Moderate Risk", "High Risk"})
    assert assign_risk_band(0.10) == "Low Risk"
    assert assign_risk_band(0.45) == "Moderate Risk"
    assert assign_risk_band(0.80) == "High Risk"


def test_batch_validation_catches_bad_inputs(trained_artifacts) -> None:
    _, _, test_df = trained_artifacts
    valid_sample = test_df.head(5)[ALL_FEATURES].copy()

    # Missing column
    bad_missing = valid_sample.drop(columns=["sessions_14d"])
    ok, errs, _ = validate_prediction_dataframe(bad_missing)
    assert not ok
    assert any("Missing" in e for e in errs)

    # Negative value in non-negative column
    bad_neg = valid_sample.copy()
    bad_neg.iloc[0, bad_neg.columns.get_loc("sessions_14d")] = -3
    ok, errs, _ = validate_prediction_dataframe(bad_neg)
    assert not ok
    assert any("non-negative" in e for e in errs)

    # Out-of-bounds win rate
    bad_wr = valid_sample.copy()
    bad_wr.iloc[0, bad_wr.columns.get_loc("win_rate_14d")] = 1.5
    ok, errs, _ = validate_prediction_dataframe(bad_wr)
    assert not ok
    assert any("win_rate_14d" in e for e in errs)


def test_single_player_shap_explanation(trained_artifacts) -> None:
    bundle, _, test_df = trained_artifacts
    expl = explain_single_player(
        pipeline=bundle["pipeline"],
        player_row=test_df.iloc[[0]][ALL_FEATURES],
        X_background=bundle["background_sample"],
        top_k=6,
    )
    assert len(expl) == 6
    assert np.isfinite(expl["shap_contribution"]).all()
    assert set(expl["direction"]).issubset({"Increases churn risk", "Supports retention"})
