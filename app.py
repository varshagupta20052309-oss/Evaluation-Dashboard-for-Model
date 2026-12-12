"""Interactive ML Model Card Evaluation Dashboard using Real Clinical Data."""

from __future__ import annotations

import streamlit as st

from src.charts import (
    plot_class_distribution,
    plot_confusion_matrix_heatmap,
    plot_feature_importance,
    plot_metrics_grouped_bar,
    plot_missing_values,
    plot_pr_curves,
    plot_roc_curves,
    plot_threshold_tradeoff,
)
from src.dataset import DATASET_CARD
from src.model_cards import (
    build_metrics_table,
    build_model_cards,
    export_model_cards_json,
    export_model_cards_markdown,
    generate_recommendation,
)
from src.pipeline import (
    IMBALANCE_STRATEGIES,
    ExperimentSuite,
    run_evaluation_suite,
)

st.set_page_config(
    page_title="Model Card Evaluation Dashboard | Thyroid Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { font-size: 0.78rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }
    .kpi-value { font-size: 1.45rem; font-weight: 700; color: #0F172A; margin-top: 0.2rem; }
    .kpi-sub { font-size: 0.78rem; color: #475569; margin-top: 0.15rem; }
    .rec-banner {
        background: linear-gradient(135deg, #F0FDFA 0%, #EFF6FF 100%);
        border: 1px solid #99F6E4;
        border-left: 5px solid #0D9488;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin: 0.75rem 0 1.25rem 0;
    }
    .model-card-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training and cross-validating models without data leakage...")
def get_cached_suite(
    imbalance_strategy: str,
    test_size: float,
    random_state: int = 42,
) -> ExperimentSuite:
    """Train and cache the multi-model evaluation suite for the chosen configuration."""
    return run_evaluation_suite(
        imbalance_strategy=imbalance_strategy,
        test_size=test_size,
        random_state=random_state,
    )


def _render_kpi(label: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.title("🩺 ML Model Card Evaluation Dashboard")
    st.caption(
        "Comparative evaluation of scikit-learn classifiers on a real-world imbalanced clinical "
        "dataset (**Thyroid Disease Screening — UCI / OpenML `sick`**) with leakage-free pipelines."
    )

    with st.sidebar:
        st.header("Experiment Controls")
        strategy_keys = list(IMBALANCE_STRATEGIES.keys())
        imbalance_strategy = st.selectbox(
            "Class Imbalance Strategy",
            options=strategy_keys,
            index=0,
            format_func=lambda k: IMBALANCE_STRATEGIES[k]["label"],
        )
        st.info(IMBALANCE_STRATEGIES[imbalance_strategy]["description"])

        threshold = st.slider(
            "Decision Threshold (Positive Cutoff)",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help=(
                "Adjusts the probability cutoff for predicting 'sick' (updates confusion matrices, "
                "Precision, Recall, F1, and clinical cost without retraining)."
            ),
        )

        st.subheader("Clinical Error Cost Weights")
        fn_cost = st.slider(
            "False Negative Cost (Missed Sick)",
            min_value=1.0,
            max_value=15.0,
            value=5.0,
            step=0.5,
        )
        fp_cost = st.slider(
            "False Positive Cost (Extra Lab)",
            min_value=0.5,
            max_value=5.0,
            value=1.0,
            step=0.5,
        )

        test_size = st.select_slider(
            "Held-Out Test Split",
            options=[0.20, 0.25, 0.30],
            value=0.25,
            format_func=lambda x: f"{int(x * 100)}%",
        )

    suite = get_cached_suite(imbalance_strategy=imbalance_strategy, test_size=test_size)
    metrics_df = build_metrics_table(suite, threshold=threshold, fn_cost=fn_cost, fp_cost=fp_cost)
    recommendation = generate_recommendation(suite, threshold=threshold, fn_cost=fn_cost, fp_cost=fp_cost)
    cards = build_model_cards(suite, threshold=threshold, fn_cost=fn_cost, fp_cost=fp_cost)

    best_f1_row = metrics_df.sort_values("F1-Score", ascending=False).iloc[0]
    best_auc_row = metrics_df.sort_values("ROC-AUC", ascending=False).iloc[0]
    naive_acc = 1.0 - (suite.test_positive_count / suite.test_count)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        _render_kpi(
            "Test Cohort",
            f"{suite.test_count:,} patients",
            f"{suite.test_positive_count} sick ({suite.test_positive_count / suite.test_count:.1%}) | Ratio {suite.summary.imbalance_ratio:.1f}:1",
        )
    with k2:
        _render_kpi(
            "Recommended Model",
            recommendation["recommended_model"],
            f"Lowest Clinical Cost ({recommendation['winner_metrics']['Clinical Cost']:.1f})",
        )
    with k3:
        _render_kpi(
            "Best F1-Score",
            f"{best_f1_row['F1-Score']:.3f}",
            f"{best_f1_row['Model']} (P={best_f1_row['Precision']:.2f}, R={best_f1_row['Recall']:.2f})",
        )
    with k4:
        _render_kpi(
            "Best ROC-AUC",
            f"{best_auc_row['ROC-AUC']:.4f}",
            f"{best_auc_row['Model']} (PR-AUC={best_auc_row['PR-AUC']:.3f})",
        )
    with k5:
        _render_kpi(
            "Accuracy Paradox",
            f"{naive_acc:.1%} naive",
            "All-negative baseline gets 0.000 Recall & F1",
        )

    st.markdown(
        f"""
        <div class="rec-banner">
            <strong>Model Selection Recommendation: {recommendation['recommended_model']}</strong><br/>
            <span>{recommendation['rationale']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_overview, tab_cm, tab_curves, tab_data, tab_cards = st.tabs(
        [
            "📊 Metrics Comparison",
            "🧩 Confusion Matrices & Thresholds",
            "📈 ROC & Precision-Recall Curves",
            "🗂️ Dataset & Preprocessing",
            "🪪 Model Cards & Clinical Analysis",
        ]
    )

    with tab_overview:
        st.subheader(
            f"Shared Held-Out Test Set Evaluation (n = {suite.test_count}, Threshold = {threshold:.2f})"
        )
        display_cols = [
            "Model",
            "Family",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
            "PR-AUC",
            "Specificity",
            "Accuracy",
            "TP",
            "FP",
            "FN",
            "TN",
            "Clinical Cost",
            "CV ROC-AUC",
            "CV F1",
        ]
        styled_df = (
            metrics_df[display_cols]
            .style.format(
                {
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "ROC-AUC": "{:.4f}",
                    "PR-AUC": "{:.4f}",
                    "Specificity": "{:.4f}",
                    "Accuracy": "{:.4f}",
                    "Clinical Cost": "{:.1f}",
                }
            )
            .highlight_max(
                subset=["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
                color="#CCFBF1",
            )
            .highlight_min(subset=["Clinical Cost", "FN"], color="#DCFCE7")
        )
        st.dataframe(styled_df, use_container_width=True, hide_index=True)

        st.plotly_chart(plot_metrics_grouped_bar(metrics_df), use_container_width=True)

        st.markdown("### Why Accuracy Alone Fails Here")
        st.write(recommendation["comparison_note"])

    with tab_cm:
        st.subheader(f"Confusion Matrix Heatmaps at Decision Threshold = {threshold:.2f}")
        st.caption(
            "Rows represent actual clinical diagnosis (`Negative` vs `Sick`); columns represent model predictions. "
            "Adjust the **Decision Threshold** slider in the sidebar to inspect the False Positive / False Negative trade-off."
        )
        cm_cols = st.columns(len(suite.results))
        for col, (_, res) in zip(cm_cols, suite.results.items()):
            with col:
                st.plotly_chart(
                    plot_confusion_matrix_heatmap(res, threshold=threshold),
                    use_container_width=True,
                )

        st.divider()
        st.subheader("Threshold Sensitivity Explorer")
        selected_model_key = st.selectbox(
            "Select Model for Threshold Sweep",
            options=list(suite.results.keys()),
            format_func=lambda k: suite.results[k].display_name,
        )
        col_sweep, col_cost = st.columns([2, 1])
        with col_sweep:
            st.plotly_chart(
                plot_threshold_tradeoff(suite.results[selected_model_key], active_threshold=threshold),
                use_container_width=True,
            )
        with col_cost:
            st.markdown("#### Error Breakdown Across Models")
            err_df = metrics_df[["Model", "TP", "FP", "FN", "TN", "Clinical Cost"]].copy()
            st.dataframe(err_df, use_container_width=True, hide_index=True)
            st.caption(
                f"Clinical Cost = ({fn_cost:.1f} × FN) + ({fp_cost:.1f} × FP). "
                "Lower is better under your configured screening cost weights."
            )

    with tab_curves:
        st.subheader("Threshold-Independent Discrimination Curves")
        st.caption(
            "Diamonds (◆) mark each model's active operating point at the current sidebar threshold "
            f"(`t = {threshold:.2f}`)."
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_roc_curves(suite, threshold=threshold), use_container_width=True)
        with c2:
            st.plotly_chart(plot_pr_curves(suite, threshold=threshold), use_container_width=True)

        st.info(
            "**Interpreting ROC vs. Precision-Recall under Imbalance:** Because 93.8% of patients are "
            "negative, a large absolute increase in False Positives moves the False Positive Rate (x-axis of ROC) "
            "only slightly, which can make ROC curves look optimistic. The **Precision-Recall curve** (right) "
            "directly penalizes False Positives relative to True Positives, clearly separating models that maintain "
            "high Precision alongside high Recall (e.g., tree ensembles vs. linear models)."
        )

    with tab_data:
        st.subheader("Dataset Selection & Leakage-Free Preprocessing Audit")
        st.markdown(f"**Dataset:** {DATASET_CARD['name']} — *{DATASET_CARD['source']}*")
        st.write(DATASET_CARD["why_appropriate"])
        st.write(f"**Clinical Context:** {DATASET_CARD['business_context']}")

        ds = suite.summary
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Raw Records", f"{ds.raw_rows:,}", f"{ds.raw_cols} columns")
        d2.metric("Cleaned Unique Records", f"{ds.cleaned_rows:,}", f"-{ds.duplicates_removed} exact dupes")
        d3.metric("Dropped Columns", f"{len(ds.dropped_columns)}", ", ".join(ds.dropped_columns))
        d4.metric("Sanitized Outliers", f"{ds.implausible_ages_sanitized}", "age > 120 -> NaN")

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(plot_class_distribution(ds), use_container_width=True)
        with ch2:
            st.plotly_chart(plot_missing_values(ds.missing_summary), use_container_width=True)

        st.markdown("### Leakage-Free Pipeline Architecture")
        st.markdown(
            """
            1. **Deterministic Pre-Split Cleaning:** Drop 100%-missing `TBG` and constant `TBG_measured`; sanitize physiologically impossible `age > 120` (`age = 455`) to `NaN`; remove 61 exact duplicate rows so identical patient profiles cannot leak across train and test splits.
            2. **Stratified Train/Test Split:** Preserve exact minority-class prevalence (`6.22%`) in both training (`75%`) and held-out test (`25%`) splits.
            3. **Fold-Safe `ColumnTransformer` (Fit on Train Only):**
               - Numeric lab assays (`age`, `TSH`, `T3`, `TT4`, `T4U`, `FTI`): `SimpleImputer(strategy="median")` + `StandardScaler()`.
               - Categorical & clinical flags (`sex`, `referral_source`, 19 binary history/measurement flags): `SimpleImputer(strategy="constant", fill_value="Missing")` + `OneHotEncoder(...)`.
            4. **In-Pipeline Imbalance Handling (`imblearn.pipeline.Pipeline`):** Resampling (`SMOTE` or `RandomUnderSampler`) is executed **only inside `fit()` on training folds** during 5-fold Stratified CV and final training—never on validation folds or the held-out test set.
            """
        )

    with tab_cards:
        st.subheader("Structured Model Cards & Comparative Analysis")
        dl1, dl2, _ = st.columns([1, 1, 2])
        with dl1:
            st.download_button(
                "⬇️ Download Model Cards (Markdown)",
                data=export_model_cards_markdown(cards, recommendation),
                file_name=f"model_cards_{imbalance_strategy}_t{threshold:.2f}.md",
                mime="text/markdown",
            )
        with dl2:
            st.download_button(
                "⬇️ Download Model Cards (JSON)",
                data=export_model_cards_json(cards, recommendation),
                file_name=f"model_cards_{imbalance_strategy}_t{threshold:.2f}.json",
                mime="application/json",
            )

        for card in cards:
            m = card["metrics"]
            cm = m["confusion_matrix"]
            with st.expander(
                f"🪪 Model Card: {card['model_name']} — F1 {m['f1_score']:.3f} | ROC-AUC {m['roc_auc']:.4f} | Recall {m['recall']:.3f}",
                expanded=(card["model_key"] == recommendation["recommended_key"]),
            ):
                left, right = st.columns([1.3, 1])
                with left:
                    st.markdown(f"**Model Family:** {card['family']}")
                    st.markdown(f"**Hyperparameters:** `{card['hyperparameters']}`")
                    st.markdown(f"**Imbalance Handling:** {card['imbalance_strategy']}")
                    st.markdown(f"**Intended Use:** {card['intended_use']}")
                    st.markdown(
                        f"**Metrics (@ t={m['threshold']:.2f}):** Precision `{m['precision']:.4f}` · "
                        f"Recall `{m['recall']:.4f}` · F1 `{m['f1_score']:.4f}` · "
                        f"ROC-AUC `{m['roc_auc']:.4f}` · PR-AUC `{m['pr_auc']:.4f}` · "
                        f"Specificity `{m['specificity']:.4f}`"
                    )
                    st.markdown(
                        f"**5-Fold Stratified CV:** ROC-AUC `{m['cv_roc_auc']['mean']:.4f} ± {m['cv_roc_auc']['std']:.4f}` · "
                        f"F1 `{m['cv_f1']['mean']:.4f} ± {m['cv_f1']['std']:.4f}`"
                    )
                    st.markdown(
                        f"**Confusion Matrix:** TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']}, TN={cm['tn']}"
                    )
                    st.markdown("**Strengths:**")
                    for s_item in card["strengths"]:
                        st.markdown(f"- {s_item}")
                    st.markdown("**Weaknesses:**")
                    for w_item in card["weaknesses"]:
                        st.markdown(f"- {w_item}")
                    st.markdown(f"**False Positive vs. False Negative Trade-off:** {card['tradeoff_notes']}")
                    st.markdown(f"**Limitations:** {card['ethical_and_clinical_limitations']}")
                with right:
                    st.plotly_chart(
                        plot_feature_importance(suite.results[card["model_key"]], top_n=8),
                        use_container_width=True,
                    )

        st.divider()
        st.subheader("Executive Model Comparison & Business Decision Analysis")
        st.markdown(f"- **Primary Recommendation:** {recommendation['rationale']}")
        st.markdown(f"- **Baseline & Accuracy Paradox Context:** {recommendation['comparison_note']}")
        st.markdown(f"- {recommendation['tradeoff_guidance']}")


if __name__ == "__main__":
    main()
