"""Page 5: Model Performance, Calibration & Global Explainability."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_utils import inject_shared_chrome, load_evaluation_summary
from src.feature_engineering import FEATURE_DESCRIPTIONS

st.set_page_config(page_title="Model Performance | GamePulse", page_icon="📈", layout="wide")
inject_shared_chrome(
    page_title="Model Performance, Calibration & Explainability",
    subtitle="Leakage-safe chronological evaluation, class-imbalance comparison, calibration analysis, and global feature importance.",
)

summary = load_evaluation_summary()
test_meta = summary["splits"]["test"]

# Explicit model & evaluation metadata
m1, m2, m3, m4 = st.columns(4)
m1.metric("Selected Best Model", summary["best_model_name"].split(" (")[0], help=summary["best_model_name"])
m2.metric("Model Version", f"v{summary['model_version']}")
m3.metric("Test Snapshot & Window", test_meta["snapshot"], help=f"Prediction window: {test_meta['prediction_window']}")
m4.metric("Test Churn Prevalence", f"{test_meta['churn_rate'] * 100:.2f}%", help=f"n = {test_meta['rows']:,} eligible players")

st.info(
    f"**Target Definition:** `{summary['target_definition']}`  \n"
    f"**Selection Criterion:** `{summary['selection_criterion']}` | "
    f"**Validation-Tuned Threshold:** `{summary['best_threshold']:.2f}` | "
    f"**Test Prediction Window:** `{test_meta['prediction_window']}`"
)

# Model Comparison Table
st.subheader("1. Chronological Test-Set Model & Imbalance Strategy Comparison")
comp_rows = []
for m in summary["models"]:
    t = m["test"]
    v = m["validation"]
    comp_rows.append(
        {
            "Model": m["model_name"],
            "Imbalance Strategy": m["imbalance_strategy"],
            "Val Threshold": m["selected_threshold"],
            "Val PR-AUC": round(v["pr_auc"], 4),
            "Test PR-AUC": round(t["pr_auc"], 4),
            "Test ROC-AUC": round(t["roc_auc"], 4),
            "Test F1": round(t["f1"], 4),
            "Test Precision": round(t["precision"], 4),
            "Test Recall": round(t["recall"], 4),
            "Test Brier": round(t["brier_score"], 4),
        }
    )

comp_df = pd.DataFrame(comp_rows).sort_values("Test PR-AUC", ascending=False).reset_index(drop=True)
st.dataframe(comp_df, use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("2. Confusion Matrix & Threshold Trade-off Inspector")

model_names = [m["model_name"] for m in summary["models"]]
default_idx = model_names.index(summary["best_model_name"])
chosen_name = st.selectbox("Inspect Test Curves & Confusion Matrix for Model:", model_names, index=default_idx)
chosen = next(m for m in summary["models"] if m["model_name"] == chosen_name)
cm = chosen["test"]["confusion_matrix"]

cm_col, trade_col = st.columns([1, 1.4])
with cm_col:
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Retained (0)", "Predicted Churn (1)"],
            y=["Actual Retained (0)", "Actual Churn (1)"],
            text=[[f"TN: {cm['tn']:,}", f"FP: {cm['fp']:,}"], [f"FN: {cm['fn']:,}", f"TP: {cm['tp']:,}"]],
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig_cm.update_layout(title=f"Confusion Matrix (Threshold = {chosen['selected_threshold']:.2f})", height=340)
    st.plotly_chart(fig_cm, use_container_width=True)

with trade_col:
    st.markdown(
        f"""
        **Validation Threshold & Error Trade-Off Analysis ({chosen_name}):**
        - **Selected Threshold:** `{chosen['selected_threshold']:.2f}` (tuned on validation snapshot `{summary['splits']['validation']['snapshot']}` to maximize F1, never on test data).
        - **False Positives (FP = {cm['fp']:,}):** Active players flagged as likely to churn. In a low-friction retention setting (e.g., an optional in-game event prompt), FPs carry low cost if messaging avoids spam.
        - **False Negatives (FN = {cm['fn']:,}):** Churning players missed by the model. Raising recall catches more at-risk players at the expense of lower precision.
        - **Class Weighting / SMOTE vs. Unweighted:** Notice that `class_weight='balanced'` and `SMOTE` boost raw minority-class recall at default `0.50` cutoffs, while unweighted models often achieve lower **Brier Scores** (better raw probability calibration). Tuning the decision threshold on validation data aligns both strategies fairly.
        """
    )

st.markdown("---")
st.subheader("3. ROC, Precision-Recall, and Calibration Curves (Test Set)")

compare_set = {
    summary["best_model_name"],
    chosen_name,
    "Logistic Regression (Unweighted)",
    "Logistic Regression (Weighted)",
    "Random Forest (Weighted)",
    "XGBoost (Unweighted)",
}

tab_roc_pr, tab_cal = st.tabs(["ROC & Precision-Recall Curves", "Probability Calibration Curve"])

with tab_roc_pr:
    c1, c2 = st.columns(2)
    with c1:
        fig_roc = go.Figure()
        for m in summary["models"]:
            if m["model_name"] in compare_set:
                roc = m["test"]["curves"]["roc"]
                fig_roc.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"{m['model_name']} ({m['test']['roc_auc']:.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random (0.500)"))
        fig_roc.update_layout(
            title="Test ROC Curves",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=430,
            margin=dict(l=20, r=20, t=50, b=90),
            legend=dict(orientation="h", yanchor="top", y=-0.22, x=0, font=dict(size=10)),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c2:
        fig_pr = go.Figure()
        for m in summary["models"]:
            if m["model_name"] in compare_set:
                pr = m["test"]["curves"]["pr"]
                fig_pr.add_trace(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", name=f"{m['model_name']} ({m['test']['pr_auc']:.3f})"))
        fig_pr.add_hline(y=test_meta["churn_rate"], line_dash="dash", line_color="gray", annotation_text=f"Baseline ({test_meta['churn_rate']:.2f})")
        fig_pr.update_layout(
            title="Test Precision-Recall Curves",
            xaxis_title="Recall",
            yaxis_title="Precision",
            height=430,
            margin=dict(l=20, r=20, t=50, b=90),
            legend=dict(orientation="h", yanchor="top", y=-0.22, x=0, font=dict(size=10)),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

with tab_cal:
    fig_cal = go.Figure()
    for m in summary["models"]:
        if m["model_name"] in compare_set:
            cal = m["test"]["curves"]["calibration"]
            fig_cal.add_trace(go.Scatter(x=cal["prob_pred"], y=cal["prob_true"], mode="lines+markers", name=f"{m['model_name']} (Brier={m['test']['brier_score']:.3f})"))
    fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Perfect Calibration"))
    fig_cal.update_layout(
        title="Probability Calibration Curves (10 Quantile Bins)",
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Observed Churn Fraction",
        height=430,
        margin=dict(l=20, r=20, t=50, b=90),
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0, font=dict(size=10)),
    )
    st.plotly_chart(fig_cal, use_container_width=True)

st.markdown("---")
st.subheader(f"4. Global Feature Importance ({summary['best_model_name']})")
st.caption("Feature importance reflects predictive contribution to the model, not causal impact on player behavior.")

perm_df = pd.DataFrame(summary["explainability"]["permutation_importance"]).head(15)
shap_df = pd.DataFrame(summary["explainability"]["shap_global_importance"]).head(15)

g1, g2 = st.columns(2)
with g1:
    fig_perm = px.bar(
        perm_df.iloc[::-1],
        x="importance_mean",
        y="feature",
        orientation="h",
        error_x="importance_std",
        title="Permutation Importance (Top 15)",
        labels={"importance_mean": "Mean PR-AUC Drop", "feature": ""},
        color_discrete_sequence=["#38BDF8"],
        height=450,
    )
    fig_perm.update_layout(margin=dict(l=10, r=20, t=50, b=40))
    st.plotly_chart(fig_perm, use_container_width=True)

with g2:
    fig_shap = px.bar(
        shap_df.iloc[::-1],
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title="Mean |SHAP| Impact (Top 15)",
        labels={"mean_abs_shap": "Mean |SHAP| Value", "feature": ""},
        color_discrete_sequence=["#A855F7"],
        height=450,
    )
    fig_shap.update_layout(margin=dict(l=10, r=20, t=50, b=40))
    st.plotly_chart(fig_shap, use_container_width=True)

with st.expander("Engineered Feature Dictionary (Leakage-Free Observation Window)"):
    dict_df = pd.DataFrame([{"Feature": k, "Description": v} for k, v in FEATURE_DESCRIPTIONS.items()])
    st.dataframe(dict_df, use_container_width=True, hide_index=True)
