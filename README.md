# Customer Churn Prediction

End-to-end machine learning project to predict customer churn risk, enabling proactive retention interventions. Covers the full ML lifecycle: exploratory analysis, feature engineering, model training and comparison, interpretability, and a productionisation roadmap.

---

## Results Summary

| Model | PR-AUC | ROC-AUC | Recall@Top20% |
|---|---|---|---|
| **Neural Network (PyTorch)** | **0.9641** | **0.9733** | 0.358 |
| LightGBM | 0.9627 | 0.9751 | **0.359** |
| CatBoost | 0.9626 | 0.9746 | 0.356 |
| XGBoost | 0.9621 | 0.9746 | 0.357 |
| Random Forest | 0.9617 | 0.9718 | 0.360 |
| Logistic Regression (baseline) | 0.8324 | 0.8233 | 0.333 |

**Best overall:** PyTorch Neural Network (PR-AUC 0.9641, ROC-AUC 0.9733)  
**Best sklearn model:** LightGBM — 5-fold CV PR-AUC: 0.9675 ± 0.0044

> PR-AUC was chosen as the primary metric given class imbalance. Recall@Top20% reflects the business priority of correctly identifying the highest-risk customers within a fixed intervention budget.

---

## Project Structure

```
churn-prediction/
├── exploratory_data_analysis.ipynb   ← EDA, data quality, segment analysis
├── predictive_modelling.ipynb        ← Model training, evaluation, interpretability
├── data/
│   └── raw/
│       └── churn.csv                 ← Source dataset (see Data Setup below)
├── models/
│   ├── lightgbm_best_sklearn_model.pkl
│   ├── neural_network_pytorch_model_state.pt
│   ├── neural_network_pytorch_scaler.pkl
│   ├── preprocessing_artifacts.pkl
│   ├── model_metadata.json           ← Full metrics, hyperparameters, feature list
│   ├── model_comparison.csv
│   ├── shap_values.npy
│   └── shap_feature_importance.csv
├── reports/
│   └── figures/                      ← 25+ EDA and model evaluation plots
├── requirements.txt
└── README.md
```

---

## Methodology

### 1. Exploratory Data Analysis
- Data profiling: types, missingness, cardinality
- Data quality remediation: `?` placeholders → nulls; `Error` strings in numeric fields → imputed; negative values in time/frequency fields clipped to zero
- Target distribution and missingness pattern analysis
- Segment-level churn analysis by categorical drivers (membership, region, internet option, complaint status)
- Statistical validation: t-tests and Cohen's d for numeric features; chi-squared tests for categorical associations
- Correlation and bivariate interaction analysis
- Cohort analysis by joining period

### 2. Feature Engineering
31 features used in final models, including engineered signals:

| Feature | Description |
|---|---|
| `engagement_score` | Composite of time spent and login frequency |
| `value_score` | Composite of transaction value and wallet points |
| `is_recently_active` / `is_inactive` | Recency flags derived from `days_since_last_login` |
| `has_unresolved_complaint` | Derived from complaint + complaint status fields |
| `customer_age_days` | Days since joining (from `joining_date`) |
| `visit_time_category` | Binned hour of last visit |

### 3. Modelling
- **Train/test split:** stratified 80/20
- **Class imbalance:** SMOTE applied to training data only; in-fold SMOTE used in cross-validation to prevent leakage
- **Models evaluated:** Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, PyTorch Neural Network
- **Validation:** 5-fold stratified cross-validation

### 4. Interpretability
- Built-in tree feature importance
- Permutation importance
- SHAP values (global summary and per-feature contribution plots)

**Top 10 features by SHAP importance:**
`membership_category`, `points_in_wallet`, `avg_transaction_value`, `customer_age_days`, `past_complaint`, `complaint_status`, `joining_year`, `used_special_discount`, `days_since_last_login`, `offer_application_preference`

---

## Key Findings

- **Complaint history is the strongest churn signal** — customers with unresolved complaints churn at significantly higher rates across all segments
- **Recency matters:** high `days_since_last_login` is a leading indicator of churn risk
- **Engagement and value features** (time spent, transaction behaviour, wallet points) provide strong complementary signals
- **Membership tier** is the top SHAP feature — lower-tier members are disproportionately at risk
- Gradient boosting models (LightGBM, CatBoost, XGBoost) perform comparably at this scale; the PyTorch model edges ahead on PR-AUC

---

## Productionisation Roadmap

**Deployment:**
- Weekly batch scoring pipeline — score all active customers, rank by predicted churn probability
- LightGBM recommended for production (sklearn-compatible, fast inference, near-identical performance to neural network)
- Model and prediction logging for audit trail

**Monitoring:**
- Track PR-AUC, Recall@Top20%, and calibration drift on a rolling window
- Feature and data drift checks (distribution shift on top SHAP features)
- Retraining trigger policy tied to drift thresholds

**Field validation:**
- A/B test: model-guided retention outreach vs. current strategy
- Primary metric: retention rate uplift within the top 20% predicted-risk cohort
- Secondary: intervention efficiency (cost per retained customer)

---

## Setup

**Requirements:** Python 3.8+

```bash
pip install -r requirements.txt
```

### Data Setup

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/undersc0re/predict-the-churn-risk-rate) and place it at:

```
data/raw/churn.csv
```

```bash
mkdir -p data/raw reports/figures models
# copy churn.csv into data/raw/
```

### Running the Notebooks

```bash
# Step 1 — Exploratory Data Analysis
jupyter notebook exploratory_data_analysis.ipynb

# Step 2 — Predictive Modelling
jupyter notebook predictive_modelling.ipynb
```

In each notebook: `Kernel → Restart & Run All`

Pre-computed model artifacts are saved in `models/` and figures in `reports/figures/` — you can inspect results without re-running training.

---

## Tech Stack

| Category | Tools |
|---|---|
| Data processing | pandas, numpy, scipy |
| ML — gradient boosting | LightGBM, XGBoost, CatBoost |
| ML — deep learning | PyTorch |
| ML — baseline / utilities | scikit-learn, imbalanced-learn |
| Interpretability | SHAP |
| Visualisation | matplotlib, seaborn |
