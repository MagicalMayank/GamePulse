# GamePulse — Player Churn Prediction & Engagement Analytics Platform

> **Disclaimer:** GamePulse is an independent end-to-end data science portfolio project. All player records, gameplay sessions, transactions, churn labels, and model metrics are **100% synthetic** (`seed=42`) and do **not** represent real players or Electronic Arts (EA) systems, data, or business outcomes.

---

## Why GamePulse? (Project Utility & Real-World Value)

Live-service games lose players quietly before they ever stop logging in completely—session frequency drops, match win rates dip, progression stalls, or gaps between logins widen. By the time a player is completely inactive, re-engagement is far harder and costlier.

**GamePulse solves the early-warning and decision-support gap** by turning raw session and purchase telemetry into actionable, explainable retention intelligence:

- **Early Risk Detection (7-Day Horizon):** Estimates each active player's probability of becoming inactive over the next 7 days using strictly point-in-time (`<= t`) historical behavior—giving live-ops and product teams lead time before disengagement becomes permanent.
- **Explainable Predictions, Not Black-Box Scores:** Pairs every risk score with **SHAP feature attributions** and **permutation importance**, showing *why* a player is flagged (e.g., falling recent 7-day sessions, rising days since last login, or stalled progression) so teams can tailor non-intrusive interventions rather than sending generic blasts.
- **Actionable Player Segmentation:** Groups the active player base into five transparent behavioral segments (`Highly Engaged`, `Casual`, `New Players`, `Declining Engagement`, `At-Risk`) and pairs segment churn rates with **A/B-testable retention hypotheses**.
- **Leakage-Safe Engineering Reference:** Serves as a clean, reproducible blueprint for time-aware churn modeling—enforcing disjoint chronological snapshot windows, train-only SMOTE/imbalance handling, validation threshold tuning, probability calibration checks, and SQL-to-Pandas parity verification.
- **Self-Service Scoring & Analytics UI:** Equips non-technical stakeholders with an interactive 5-page Streamlit workspace to monitor DAU/WAU, inspect individual player histories, run what-if simulations, and score batch CSV cohorts with strict input validation.

### Who Benefits & Decisions Enabled

| Role | Primary Utility in GamePulse | Decisions Supported |
|---|---|---|
| **Product / Live-Ops Lead** | Executive Overview, Cohort Heatmap & Retention Insights | Track DAU/WAU health, spot drop-offs by device or acquisition channel, and prioritize A/B tests for high-churn segments. |
| **Retention / CRM Analyst** | Player Analytics & Churn Prediction (Single + Batch CSV) | Inspect player session/spend trajectories, score player cohorts into `Low` / `Moderate` / `High` risk bands, and design targeted opt-in re-engagement campaigns. |
| **Data Scientist / ML Engineer** | Model Performance, SQLite Queries & Notebooks | Benchmark unweighted vs. class-weighted vs. SMOTE pipelines, inspect calibration (Brier score) vs. ranking (PR-AUC / ROC-AUC), and validate zero target leakage. |

---

## End-to-End Architecture & Workflow

GamePulse implements a complete, reproducible pipeline from raw telemetry to interactive deployment:

1. **Reproducible Synthetic Data Pipeline**: Generates 10,000 fictional players, 369,446 gameplay sessions, and 12,682 simulated purchases across 120 calendar days (`2025-09-01` to `2025-12-29`).
2. **Validation & SQLite Analytics**: Enforces primary/foreign-key integrity, date ordering, and numeric bounds; persists data to SQLite (`data/processed/gamepulse.db`) and validates 7 documented SQL analytics queries against Pandas.
3. **Leakage-Free Feature Engineering**: Constructs strictly point-in-time (`<= t`) behavioral features using disjoint chronological snapshots.
4. **Model Comparison & Imbalance Handling**: Evaluates 9 model configurations across Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, and XGBoost, comparing Unweighted, `class_weight="balanced"`, and train-only `SMOTE` pipelines.
5. **Calibration & Explainability**: Tunes decision thresholds on validation data, reports ROC-AUC, PR-AUC, F1, Precision, Recall, Confusion Matrix, Calibration Curves, and Brier Score, and provides global + local SHAP and permutation-importance explanations.
6. **Segmentation & Testable Hypotheses**: Defines 5 deterministic behavioral segments and translates findings into A/B-testable retention hypotheses.
7. **Interactive 5-Page Streamlit Dashboard**: Provides Executive Overview, Player Analytics, Churn Prediction (single-player SHAP + validated batch CSV scoring), Retention Insights, and Model Performance pages.

---

## Operational Churn Definition & Chronological Splits

For an eligible active player at snapshot date $t$ (`registration_date <= t - 13 days` and $\ge 1$ session in the observation window):

- **Observation Window:** $[t - 13\text{ days}, t]$ (14 calendar days ending on and including $t$)
- **Prediction Window:** $[t + 1\text{ day}, t + 7\text{ days}]$ (7 calendar days immediately following $t$)
- **Target Label:** `churn = 1` if the player has `0` recorded sessions in $[t+1, t+7]$, else `0`.

All snapshots use **completely disjoint** observation and prediction windows to eliminate temporal leakage:

| Split | Snapshot Date(s) | Eligible Rows | Observed Churn Rate |
|---|---|---:|---:|
| **Train** | `2025-10-12`, `2025-11-02` | 9,941 | 21.53% |
| **Validation** | `2025-11-23` | 6,300 | 21.10% |
| **Test** | `2025-12-14` (window `2025-12-15` to `2025-12-21`) | 7,043 | 22.25% |

---

## Measured Model Performance (Held-Out Test Snapshot `2025-12-14`)

Models were trained only on Train snapshots, ranked by **Validation PR-AUC**, and threshold-tuned on **Validation F1** before single-pass evaluation on the held-out Test snapshot:

| Model | Imbalance Strategy | Val Threshold | Test PR-AUC | Test ROC-AUC | Test F1 | Precision | Recall | Brier Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (Weighted)** | Class Weighting | 0.52 | **0.5591** | 0.8308 | 0.5786 | 0.4979 | 0.6905 | 0.1565 |
| **XGBoost (Unweighted)** | Unweighted | 0.24 | 0.5589 | 0.8299 | 0.5738 | 0.4734 | **0.7281** | **0.1296** |
| **Random Forest (SMOTE)** | SMOTE (Train Only) | 0.45 | 0.5576 | **0.8312** | 0.5817 | 0.4944 | 0.7064 | 0.1444 |
| **XGBoost (Weighted)** | Class Weighting | 0.55 | 0.5541 | 0.8256 | 0.5687 | 0.4930 | 0.6720 | 0.1593 |
| **Logistic Regression (Unweighted)** *(Selected via Val PR-AUC)* | Unweighted | 0.31 | 0.5525 | 0.8209 | 0.5692 | **0.5218** | 0.6260 | 0.1311 |
| **HistGradientBoosting (Weighted)** | Class Weighting | 0.52 | 0.5511 | 0.8238 | 0.5699 | 0.4823 | 0.6962 | 0.1591 |
| **Logistic Regression (Weighted)** | Class Weighting | 0.55 | 0.5510 | 0.8213 | **0.5836** | 0.4949 | 0.7109 | 0.1680 |
| **Logistic Regression (SMOTE)** | SMOTE (Train Only) | 0.54 | 0.5492 | 0.8198 | 0.5765 | 0.4858 | 0.7090 | 0.1684 |
| **Decision Tree (Weighted)** | Class Weighting | 0.60 | 0.5329 | 0.8147 | 0.5722 | 0.5129 | 0.6471 | 0.1746 |

- **Top Predictive Features (Permutation Importance & Mean |SHAP|):** `total_session_duration_14d`, `active_days_14d`, `days_since_last_login`, `estimated_level_at_t`, `sessions_7d`, and `total_wins_14d`.
- **Key Observation:** Unweighted models (`XGBoost (Unweighted)` Brier `0.1296`, `Logistic Regression (Unweighted)` Brier `0.1311`) produce better-calibrated raw probabilities than `class_weight="balanced"` or `SMOTE`, while validation threshold tuning aligns F1 across both approaches.

---

## Behavioral Segmentation & Retention Hypotheses (`2025-12-14`)

| Segment | Players | Share (%) | Observed Churn Rate (%) | Avg 14d Sessions | Avg Days Since Login |
|---|---:|---:|---:|---:|---:|
| **Highly Engaged** | 1,931 | 27.42% | 3.06% | 14.43 | 0.27 |
| **Casual** | 2,998 | 42.57% | 21.95% | 4.56 | 1.35 |
| **New Players** | 284 | 4.03% | 24.65% | 4.79 | 1.22 |
| **Declining Engagement** | 860 | 12.21% | 24.53% | 6.47 | 3.25 |
| **At-Risk** | 970 | 13.77% | 58.66% | 1.64 | 9.20 |

All retention recommendations are framed strictly as **testable hypotheses** requiring randomized A/B experiments (e.g., opt-in weekend goal reminders for Declining Engagement players, low-friction return digests for At-Risk players, and guided onboarding pacing for New Players).

---

## Dashboard & Analysis Screenshots

![Daily Active Players Trend](docs/screenshots/01_dau_trend.png)
![Cohort Retention Heatmap](docs/screenshots/02_cohort_retention_heatmap.png)
![Segment Churn Rates](docs/screenshots/03_segment_churn_rates.png)
![Model ROC, PR & Calibration Curves](docs/screenshots/04_model_curves_calibration.png)
![Streamlit Model Performance Dashboard](docs/screenshots/05_streamlit_dashboard.png)

---

## Repository Structure

```text
GamePulse/
├── app.py                              # Streamlit landing page
├── pages/
│   ├── 1_Overview.py                   # Executive KPIs, DAU/WAU, device & channel churn
│   ├── 2_Player_Analytics.py           # Player lookup from SQLite & population benchmarks
│   ├── 3_Churn_Prediction.py           # Single-player SHAP + validated batch CSV scoring
│   ├── 4_Retention_Insights.py         # Cohort retention heatmap, segments & A/B hypotheses
│   └── 5_Model_Performance.py          # Model comparison, curves, calibration & feature importance
├── data/
│   ├── raw/                            # Generated CSVs (gitignored)
│   ├── processed/                      # SQLite DB & processed snapshots (gitignored)
│   └── README.md
├── notebooks/
│   ├── 01_data_generation.ipynb        # Synthetic generation, cleaning & SQLite checks
│   ├── 02_eda.ipynb                    # Distributions, cohort heatmap & correlations
│   ├── 03_feature_engineering.ipynb    # Snapshot windows, features & segmentation
│   └── 04_model_experimentation.ipynb  # Model comparison, calibration & SHAP
├── sql/
│   └── analytics_queries.sql           # 7 documented SQL analytics queries
├── src/
│   ├── data_generation.py
│   ├── data_processing.py
│   ├── sql_analytics.py
│   ├── feature_engineering.py
│   ├── segmentation.py
│   ├── train.py
│   ├── evaluate.py
│   ├── explainability.py
│   ├── predict.py
│   ├── run_pipeline.py
│   └── dashboard_utils.py
├── models/
│   ├── best_model.joblib
│   └── evaluation_summary.json
├── tests/
│   ├── test_features.py
│   └── test_predictions.py
├── .streamlit/config.toml
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

---

## Quickstart & Local Setup

```bash
# 1. Create and activate a Python 3.12 virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 2. Install runtime dependencies (or requirements-dev.txt for notebooks & pytest)
pip install -r requirements-dev.txt

# 3. Run the end-to-end data, SQLite, feature, and training pipeline
python -m src.run_pipeline

# 4. Run automated tests
pytest -v

# 5. Launch the interactive Streamlit dashboard
streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (large raw datasets and SQLite files are excluded by `.gitignore`, while lightweight `models/` artifacts are included).
2. In [Streamlit Community Cloud](https://share.streamlit.io/), click **New app**, select your repository, branch `main`, and main file path `app.py`.
3. On first boot in an ephemeral container, `src/dashboard_utils.py` automatically runs `ensure_artifacts_ready()` to regenerate the synthetic dataset, SQLite database, and snapshot features locally in a few seconds before caching them.
4. Keep `DEFAULT_N_PLAYERS` within free-tier memory/CPU limits (10,000 players fits comfortably within 1 GB RAM).

---

## Limitations & Ethical Considerations

- **Synthetic Scope:** Simulated player activity cannot establish how real players or EA customers behave.
- **Probabilistic Estimates:** Predicted churn probabilities are statistical estimates for a fixed 7-day operational horizon, not certainties.
- **No Causal Claims:** SHAP values, permutation importance, and segment correlations describe model associations and observed patterns; causal claims require randomized controlled experiments (A/B tests).
- **Responsible Retention:** Avoid manipulative dark patterns, aggressive notification spam, or exploitative monetization tactics.
