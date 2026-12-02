"""Model evaluation, threshold selection, and calibration utilities for GamePulse."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
) -> Tuple[float, float]:
    """Select decision threshold on validation probabilities to maximize F1 (or Youden J)."""
    thresholds = np.arange(0.10, 0.91, 0.01)
    best_t = 0.50
    best_score = -1.0

    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, preds, zero_division=0)
        elif metric == "youden":
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            tpr = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
            score = tpr - fpr
        else:
            raise ValueError(f"Unsupported threshold selection metric: {metric}")

        if score > best_score:
            best_score = float(score)
            best_t = float(round(t, 2))

    return best_t, best_score


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    include_curves: bool = True,
) -> Dict[str, Any]:
    """Compute full binary classification, ranking, and calibration metrics."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    result: Dict[str, Any] = {
        "threshold": float(threshold),
        "prevalence": float(np.mean(y_true_arr)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "brier_score": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

    if include_curves:
        fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
        prec_curve, rec_curve, _ = precision_recall_curve(y_true_arr, y_prob_arr)
        prob_true, prob_pred = calibration_curve(y_true_arr, y_prob_arr, n_bins=10, strategy="quantile")

        # Downsample ROC/PR curves cleanly for lightweight JSON storage
        roc_step = max(1, len(fpr) // 150)
        pr_step = max(1, len(prec_curve) // 150)
        result["curves"] = {
            "roc": {
                "fpr": [round(float(x), 4) for x in fpr[::roc_step]] + [1.0],
                "tpr": [round(float(x), 4) for x in tpr[::roc_step]] + [1.0],
            },
            "pr": {
                "recall": [round(float(x), 4) for x in rec_curve[::pr_step]],
                "precision": [round(float(x), 4) for x in prec_curve[::pr_step]],
            },
            "calibration": {
                "prob_pred": [round(float(x), 4) for x in prob_pred],
                "prob_true": [round(float(x), 4) for x in prob_true],
            },
        }

    return result
