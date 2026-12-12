# Evaluation Dashboard for Model Cards Using Real Data

An interactive **Machine Learning Model Evaluation & Model Cards Dashboard** built with **scikit-learn**, **imbalanced-learn**, **Plotly**, and **Streamlit** to compare classification models on a real-world imbalanced clinical dataset.

---

## 1. Real-World Dataset & Selection Rationale

- **Dataset:** Thyroid Disease Clinical Screening (`thyroid_sick.csv`, sourced from Garavan Institute / UCI Machine Learning Repository, OpenML ID `38`)
- **Domain:** Healthcare clinical screening (`sick` vs. `negative`)
- **Size & Imbalance:** `3,772` raw records (`30` columns) → `3,711` unique patient records after removing `61` exact duplicate negative rows (`3,480` negative [`93.78%`] vs. `231` positive `sick` [`6.22%`], a **`15.06:1`** class imbalance).
- **Why Appropriate:**
  1. **Accuracy Paradox:** A trivial all-negative baseline scores `93.78%` accuracy while catching `0%` of sick patients (`Recall = 0.000`, `F1 = 0.000`).
  2. **Authentic Missingness & Outliers:** Contains real missing lab measurements (`T3` 20.39%, `T4U` 10.26%, `FTI` 10.21%, `TSH` 9.78%, `TT4` 6.12%, `sex` 3.98%, `age` 0.03%), a 100%-missing assay (`TBG`), constant column (`TBG_measured`), and an implausible age outlier (`age = 455.0`).
  3. **Asymmetric Error Costs:** False Negatives delay thyroid treatment, whereas False Positives lead to confirmatory lab testing.

---

## 2. Leakage-Free Preprocessing & Imbalance Handling

All transformations that estimate data statistics or resample records are encapsulated inside an `imblearn.pipeline.Pipeline` fit strictly on the training split (`75%` stratified train / `25%` held-out test, `n = 928` test patients with `58` positive `sick` cases):

1. **Deterministic Pre-Split Audit (`src/dataset.py`):**
   - Drops 100%-missing `TBG` and constant `TBG_measured`.
   - Sanitizes physiologically impossible ages (`age <= 0` or `age > 120`, catching `age = 455.0`) to `NaN` so fold-safe imputation handles them without distorting scaling.
   - Removes `61` exact duplicate negative records prior to splitting to eliminate train-test duplicate leakage.
2. **Fold-Safe `ColumnTransformer` (`src/pipeline.py`):**
   - **Numeric features (`age`, `TSH`, `T3`, `TT4`, `T4U`, `FTI`):** `SimpleImputer(strategy="median")` + `StandardScaler()`.
   - **Categorical & clinical flags (`sex`, `referral_source`, 19 binary history/measurement flags):** `SimpleImputer(strategy="constant", fill_value="Missing")` + `OneHotEncoder(...)`.
3. **Selectable Imbalance Strategies (Train-Fold Only):**
   - **SMOTE Oversampling** (`SMOTE` applied after encoding/scaling inside `fit()` only)
   - **Class-Weighted Loss** (`class_weight="balanced"`)
   - **Random Undersampling** (`RandomUnderSampler` inside `fit()` only)
   - **No Imbalance Handling** (unweighted reference baseline)

---

## 3. Trained Classifiers & Held-Out Test Results

Three distinct `scikit-learn` classifiers are trained and evaluated on the **exact same stratified test set** (`n = 928`, `58` sick, threshold `t = 0.50`, default clinical cost weights `FN = 5.0`, `FP = 1.0`):

### Default Strategy: SMOTE Oversampling (`t = 0.50`)

| Model | Family | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP | FP | FN | TN | Clinical Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | Histogram Boosted Trees | **0.8525** | **0.8966** | **0.8740** | 0.9824 | **0.9262** | **52** | 9 | **6** | 861 | **39.0** |
| **Random Forest** | Bagged Tree Ensemble | 0.8519 | 0.7931 | 0.8214 | **0.9845** | 0.9190 | 46 | **8** | 12 | **862** | 68.0 |
| **Logistic Regression** | Linear (L2) | 0.3542 | 0.8793 | 0.5050 | 0.9598 | 0.7196 | 51 | 93 | 7 | 777 | 128.0 |

### Impact of Imbalance Handling (vs. Unweighted Baseline)
- Without imbalance handling (`none`), **Logistic Regression** drops to `Recall = 0.5345` (`FN = 27`), and both **Random Forest** and **HistGradientBoosting** drop to `Recall = 0.7414` (`FN = 15`).
- With **Class-Weighted Loss (`class_weight='balanced'`)**, **HistGradientBoosting** achieves `Precision = 0.8525`, `Recall = 0.8966`, `F1 = 0.8740`, and `ROC-AUC = 0.9863` (`Clinical Cost = 39.0`), while **Random Forest** improves to `F1 = 0.8333` (`Recall = 0.8621`).
- With **Random Undersampling**, **HistGradientBoosting** reaches `Recall = 0.9483` (`FN = 3`) at the expense of higher false alarms (`FP = 53`, `Precision = 0.5093`), illustrating the Precision-Recall trade-off.

### Business Recommendation
**HistGradientBoosting** (under either **SMOTE** or **Class-Weighted Loss**) is the preferred model for clinical thyroid triage: it catches **`52/58` (`89.7%`)** sick patients while generating only **`9`** false alarms (`85.2%` Precision), achieving the highest F1-score (`0.8740`) and lowest clinical triage cost (`39.0` vs. `68.0` for Random Forest and `128.0` for Logistic Regression).

---

## 4. Interactive Dashboard Features

- **Metrics Comparison Tab:** KPI cards, highlighted metrics table (Precision, Recall, F1, ROC-AUC, PR-AUC, Specificity, Accuracy, Confusion Matrix counts, Clinical Cost, 5-fold CV mean ± std), and grouped comparison bar chart.
- **Confusion Matrices & Thresholds Tab:** Side-by-side interactive Plotly confusion matrix heatmaps and live threshold-sensitivity sweep (`0.05`–`0.95`) updating without retraining.
- **ROC & Precision-Recall Curves Tab:** Multi-model comparative ROC and PR curves with active threshold operating markers (`◆`).
- **Dataset & Preprocessing Tab:** Dataset Card justification, class imbalance visual, missingness audit, and leakage-free pipeline breakdown.
- **Model Cards & Clinical Analysis Tab:** Structured Model Cards with top permutation-importance clinical drivers (`T3`, `FTI`, `TT4`, etc.), strengths/weaknesses, FP vs. FN trade-off guidance, and **Markdown / JSON Model Card downloads**.

---

## 5. Project Structure

```text
.
├── .streamlit/
│   └── config.toml          # Clean light UI theme
├── data/
│   └── thyroid_sick.csv     # Bundled real-world UCI/OpenML 'sick' dataset
├── src/
│   ├── __init__.py
│   ├── dataset.py           # Dataset Card, loading, static cleaning & audit
│   ├── pipeline.py          # ColumnTransformer, ImbPipeline, CV, metrics & importances
│   ├── model_cards.py       # Model Cards builder, dynamic recommendation & exports
│   └── charts.py            # Interactive Plotly charts
├── tests/
│   └── test_dashboard.py    # End-to-end pytest + Streamlit AppTest suite
├── app.py                   # Streamlit dashboard application
├── requirements.txt
└── README.md
```

---

## 6. Setup & Verification

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the interactive dashboard
streamlit run app.py

# 3. Run the automated test suite
python3 -m pytest -v
```
