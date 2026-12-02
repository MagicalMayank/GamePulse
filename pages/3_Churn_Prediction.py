"""Page 3: Churn Prediction (Single-Player SHAP & Batch CSV Scoring)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard_utils import get_model_bundle, inject_shared_chrome, load_snapshots
from src.explainability import explain_single_player
from src.feature_engineering import ALL_FEATURES
from src.predict import (
    RISK_BAND_DESCRIPTION,
    assign_risk_band,
    predict_churn_batch,
    validate_prediction_dataframe,
)

st.set_page_config(page_title="Churn Prediction | GamePulse", page_icon="🎯", layout="wide")
inject_shared_chrome(
    page_title="Churn Prediction & Local Explainability",
    subtitle="Score individual fictional players with SHAP feature attributions or run validated batch CSV predictions.",
)

snapshots = load_snapshots()
test_df = snapshots[snapshots["split"] == "test"].reset_index(drop=True)
bundle = get_model_bundle()
threshold = float(bundle["threshold"])

with st.expander("Documented Risk Bands & Decision Threshold"):
    st.markdown(
        f"""
        - **Selected Model:** `{bundle['model_name']}` (v{bundle['model_version']})
        - **Validation-Tuned Classification Threshold:** `{threshold:.2f}` (optimizing F1 on validation snapshot `{bundle['validation_snapshot']}`)
        - **Risk Bands:**
          - **Low Risk:** {RISK_BAND_DESCRIPTION['Low Risk']}
          - **Moderate Risk:** {RISK_BAND_DESCRIPTION['Moderate Risk']}
          - **High Risk:** {RISK_BAND_DESCRIPTION['High Risk']}
        """
    )

tab_single, tab_batch = st.tabs(["Single Player Prediction & SHAP", "Batch CSV Prediction"])

with tab_single:
    mode = st.radio(
        "Input Mode",
        ["Select Fictional Player (Test Snapshot 2025-12-14)", "Interactive What-If Feature Simulator"],
        horizontal=True,
    )

    if mode.startswith("Select"):
        player_ids = sorted(test_df["player_id"].tolist())
        sel_id = st.selectbox("Select Fictional Player ID", player_ids, index=0)
        row_df = test_df[test_df["player_id"] == sel_id].iloc[[0]].copy()
        actual_label = int(row_df["churn"].iloc[0])
        is_what_if = False
    else:
        st.caption("Adjust key behavioral features below (baseline defaults taken from median test player) to inspect model sensitivity.")
        med = test_df.median(numeric_only=True)
        base = test_df.iloc[[0]].copy()
        for col in med.index:
            if col in base.columns:
                base[col] = med[col]

        w1, w2, w3, w4 = st.columns(4)
        s7 = w1.slider("Sessions (Recent 7d)", 0, 20, int(med["sessions_7d"]))
        sp7 = w2.slider("Sessions (Prior 7d)", 0, 20, int(med["sessions_prior_7d"]))
        dsl = w3.slider("Days Since Last Login", 0, 13, int(med["days_since_last_login"]))
        dur = w4.slider("Avg Session Duration (min)", 5.0, 120.0, float(round(med["avg_session_duration_14d"], 1)))

        w5, w6, w7, w8 = st.columns(4)
        wr = w5.slider("14d Win Rate", 0.0, 1.0, float(round(med["win_rate_14d"], 2)), step=0.05)
        lvl = w6.slider("14d Levels Completed", 0, 60, int(med["levels_completed_14d"]))
        spend = w7.number_input("14d Simulated Spend ($)", min_value=0.0, max_value=500.0, value=float(round(med["total_spend_14d"], 2)))
        dev = w8.selectbox("Device Type", ["PC", "Console", "Mobile"])

        base["sessions_7d"] = s7
        base["sessions_prior_7d"] = sp7
        base["sessions_14d"] = max(1, s7 + sp7)
        base["active_days_14d"] = min(14, max(1, int(round((s7 + sp7) * 0.7))))
        base["days_since_last_login"] = dsl
        base["sessions_trend_diff"] = s7 - sp7
        base["activity_change_ratio"] = round((s7 + 1.0) / (sp7 + 1.0), 4)
        base["avg_session_duration_14d"] = dur
        base["total_session_duration_14d"] = round(dur * max(1, s7 + sp7), 1)
        base["win_rate_14d"] = wr
        base["levels_completed_14d"] = lvl
        base["avg_levels_per_session_14d"] = round(lvl / max(1, s7 + sp7), 4)
        base["total_spend_14d"] = spend
        base["has_purchased_14d"] = int(spend > 0)
        base["purchase_frequency_14d"] = 1 if spend > 0 else 0
        base["device_type"] = dev
        row_df = base
        actual_label = None
        is_what_if = True

    prob = float(bundle["pipeline"].predict_proba(row_df[ALL_FEATURES])[:, 1][0])
    pred_flag = int(prob >= threshold)
    risk_band = assign_risk_band(prob)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Churn Probability", f"{prob * 100:.1f}%")
    c2.metric("Risk Band", risk_band)
    c3.metric("Predicted Class (vs Threshold)", "Churn Risk (1)" if pred_flag == 1 else "Retained (0)")
    if is_what_if:
        c4.metric("Record Type", "Simulated What-If Input")
    else:
        c4.metric("Actual Held-Out Outcome", "Churned (1)" if actual_label == 1 else "Retained (0)")

    st.subheader("Local Model Explanation (SHAP Feature Attributions)")
    st.caption(
        "Note: Positive SHAP values push the predicted churn probability upward; negative values push it downward. "
        "These attributions explain model behavior and do not establish causation."
    )

    expl_df = explain_single_player(
        pipeline=bundle["pipeline"],
        player_row=row_df[ALL_FEATURES],
        X_background=bundle["background_sample"],
        top_k=10,
    )

    fig_shap = px.bar(
        expl_df.iloc[::-1],
        x="shap_contribution",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map={"Increases churn risk": "#EF4444", "Supports retention": "#10B981"},
        hover_data=["feature_value"],
        title="Top 10 Contributing Features (SHAP Impact on Predicted Churn Risk)",
        labels={"shap_contribution": "SHAP Contribution (Log-Odds / Probability Shift)", "feature": "Feature"},
        height=400,
    )
    fig_shap.add_vline(x=0.0, line_color="#94A3B8", line_width=1)
    st.plotly_chart(fig_shap, use_container_width=True)
    st.dataframe(expl_df[["feature", "feature_value", "shap_contribution", "direction"]], use_container_width=True, hide_index=True)

with tab_batch:
    st.markdown(
        "Upload a CSV containing all required engineered observation-window features (`28` columns). "
        "Missing columns, non-numeric entries, or invalid ranges will be flagged before scoring."
    )

    sample_template = test_df.head(15)[["player_id"] + ALL_FEATURES]
    st.download_button(
        label="Download Sample Input CSV (15 Fictional Players)",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="gamepulse_sample_batch_features.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Engineered Feature CSV", type=["csv"])
    if uploaded is not None:
        try:
            raw_upload = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not parse CSV file: {exc}")
            raw_upload = None

        if raw_upload is not None:
            is_valid, errors, _ = validate_prediction_dataframe(raw_upload)
            if not is_valid:
                st.error("Validation failed for uploaded CSV:")
                for err in errors:
                    st.markdown(f"- {err}")
            else:
                scored_df = predict_churn_batch(raw_upload, bundle)
                st.success(f"Successfully scored {len(scored_df):,} row(s) using `{bundle['model_name']}`.")

                b1, b2, b3 = st.columns(3)
                b1.metric("Rows Scored", f"{len(scored_df):,}")
                b2.metric("Mean Predicted Churn Prob", f"{scored_df['churn_probability'].mean() * 100:.2f}%")
                b3.metric("High Risk Count (>= 0.60)", f"{int((scored_df['risk_band'] == 'High Risk').sum()):,}")

                band_counts = scored_df["risk_band"].value_counts().reindex(["Low Risk", "Moderate Risk", "High Risk"], fill_value=0).reset_index()
                band_counts.columns = ["Risk Band", "Players"]
                fig_band = px.bar(
                    band_counts,
                    x="Risk Band",
                    y="Players",
                    color="Risk Band",
                    color_discrete_map={"Low Risk": "#10B981", "Moderate Risk": "#F59E0B", "High Risk": "#EF4444"},
                    title="Batch Prediction Risk Band Distribution",
                    height=320,
                )
                st.plotly_chart(fig_band, use_container_width=True)

                display_cols = (["player_id"] if "player_id" in scored_df.columns else []) + [
                    "churn_probability", "predicted_churn", "risk_band", "sessions_14d", "days_since_last_login", "device_type"
                ]
                st.dataframe(scored_df[display_cols].head(100), use_container_width=True, hide_index=True)

                st.download_button(
                    label="Download Scored Predictions CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="gamepulse_batch_predictions.csv",
                    mime="text/csv",
                )
