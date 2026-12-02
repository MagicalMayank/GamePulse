"""GamePulse — Player Churn Prediction & Engagement Analytics Platform (Streamlit Entry Point)."""

from __future__ import annotations

import streamlit as st

from src.dashboard_utils import inject_shared_chrome, load_evaluation_summary, load_snapshots

st.set_page_config(
    page_title="GamePulse | Player Churn & Engagement Analytics",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_shared_chrome(
    page_title="GamePulse — Player Churn & Engagement Analytics",
    subtitle="End-to-end synthetic player telemetry, SQL analytics, leakage-free churn modeling, SHAP explainability, and retention insights.",
)

snapshots = load_snapshots()
eval_summary = load_evaluation_summary()
test_df = snapshots[snapshots["split"] == "test"]
best_name = eval_summary["best_model_name"]
best_entry = next(m for m in eval_summary["models"] if m["model_name"] == best_name)
best_test = best_entry["test"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Eligible Players", f"{len(test_df):,}", help="Active eligible players on 2025-12-14")
c2.metric("7-Day Churn Rate", f"{test_df['churn'].mean() * 100:.2f}%", help="No sessions in 2025-12-15 to 2025-12-21")
c3.metric("Best Model", best_name.split(" (")[0], help=f"Full name: {best_name}")
c4.metric("PR / ROC-AUC", f"{best_test['pr_auc']:.3f} / {best_test['roc_auc']:.3f}")

st.markdown("---")
st.subheader("Platform Pages")

col_a, col_b = st.columns(2)
with col_a:
    st.markdown(
        """
        - **1. Executive Overview** — Population KPIs, active vs. churned splits, DAU/WAU trends, and churn breakdown by device & channel.
        - **2. Player Analytics** — Inspect any fictional `player_id` from SQLite, explore session & purchase history, and benchmark against population medians.
        - **3. Churn Prediction** — Predict single-player churn risk with local SHAP explanations, or score batch CSVs with strict schema validation.
        """
    )
with col_b:
    st.markdown(
        """
        - **4. Retention Insights** — Registration cohort retention heatmap, rule-based behavioral segments, and testable A/B retention hypotheses.
        - **5. Model Performance** — Leakage-safe chronological model comparison, imbalance strategy trade-offs, calibration curves, confusion matrix, and global feature importance.
        """
    )

st.info(
    "Use the left sidebar to navigate across the five analytical pages. "
    "All predictions are probabilistic estimates on simulated records, not certainties or causal proof."
)
