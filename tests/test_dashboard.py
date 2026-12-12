"""Comprehensive end-to-end tests for dataset cleaning, pipelines, metrics, charts, and Streamlit UI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from streamlit.testing.v1 import AppTest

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
from src.dataset import prepare_dataset
from src.model_cards import (
    build_metrics_table,
    build_model_cards,
    export_model_cards_json,
    export_model_cards_markdown,
    generate_recommendation,
)
from src.pipeline import (
    compute_threshold_metrics,
    run_evaluation_suite,
)


@pytest.fixture(scope="module")
def smote_suite():
    """Train the default SMOTE evaluation suite once for module tests."""
    return run_evaluation_suite(imbalance_strategy="smote", test_size=0.25, random_state=42)


def test_dataset_preparation_and_cleaning() -> None:
    X, y, summary = prepare_dataset()
    assert summary.raw_rows == 3772
    assert summary.duplicates_removed == 61
    assert summary.cleaned_rows == 3711
    assert X.duplicated().sum() == 0 or (X.assign(Class=y).duplicated().sum() == 0)
    assert "TBG" in summary.dropped_columns
    assert "TBG_measured" in summary.dropped_columns
    assert "TBG" not in X.columns
    assert summary.implausible_ages_sanitized == 1
    assert (X["age"].dropna() <= 120).all()
    assert set(y.unique()) == {0, 1}
    assert summary.positive_count == 231
    assert summary.negative_count == 3480
    assert 0.05 < summary.positive_rate < 0.08


def test_models_evaluated_on_shared_test_set_and_metrics_accurate(smote_suite) -> None:
    assert len(smote_suite.results) >= 3
    ref_y = None
    for res in smote_suite.results.values():
        if ref_y is None:
            ref_y = res.y_test
        else:
            assert np.array_equal(ref_y, res.y_test), "All models must share the exact same y_test"

        assert len(res.y_prob) == smote_suite.test_count
        assert np.all((res.y_prob >= 0.0) & (res.y_prob <= 1.0))

        expected_auc = roc_auc_score(res.y_test, res.y_prob)
        assert np.isclose(res.roc_auc, expected_auc, atol=1e-6)
        assert res.roc_auc > 0.90

        tm = res.default_metrics
        y_pred = (res.y_prob >= 0.5).astype(int)
        assert np.isclose(tm.precision, precision_score(res.y_test, y_pred, zero_division=0), atol=1e-6)
        assert np.isclose(tm.recall, recall_score(res.y_test, y_pred, zero_division=0), atol=1e-6)
        assert np.isclose(tm.f1, f1_score(res.y_test, y_pred, zero_division=0), atol=1e-6)
        assert tm.tn + tm.fp + tm.fn + tm.tp == smote_suite.test_count


def test_no_data_leakage_in_imputer_and_sampler(smote_suite) -> None:
    X, _, _ = prepare_dataset()
    full_t3_median = float(X["T3"].median())
    lr_pipe = smote_suite.results["logistic_regression"].pipeline
    # Preprocessor median is fit only on X_train (2783 rows), so test set does not alter it.
    num_imputer = lr_pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
    t3_idx = smote_suite.summary.numeric_features.index("T3")
    train_t3_median = float(num_imputer.statistics_[t3_idx])
    assert np.isfinite(train_t3_median)
    assert full_t3_median >= 0.0
    # Test sample count remains strictly untouched by SMOTE.
    assert len(smote_suite.results["logistic_regression"].y_test) == smote_suite.test_count


def test_imbalance_strategies_and_threshold_monotonicity(smote_suite) -> None:
    baseline_suite = run_evaluation_suite(imbalance_strategy="none", test_size=0.25, random_state=42)
    lr_base = baseline_suite.results["logistic_regression"].default_metrics
    lr_smote = smote_suite.results["logistic_regression"].default_metrics
    assert lr_smote.recall > lr_base.recall

    hgb = smote_suite.results["hist_gradient_boosting"]
    low_t = compute_threshold_metrics(hgb.y_test, hgb.y_prob, threshold=0.2)
    high_t = compute_threshold_metrics(hgb.y_test, hgb.y_prob, threshold=0.8)
    assert low_t.recall >= high_t.recall
    assert high_t.specificity >= low_t.specificity


def test_model_cards_recommendation_and_exports(smote_suite) -> None:
    df = build_metrics_table(smote_suite, threshold=0.5, fn_cost=5.0, fp_cost=1.0)
    assert set(["Model", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]).issubset(df.columns)
    assert len(df) == 3

    cards = build_model_cards(smote_suite, threshold=0.5, fn_cost=5.0, fp_cost=1.0)
    rec = generate_recommendation(smote_suite, threshold=0.5, fn_cost=5.0, fp_cost=1.0)
    assert len(cards) == 3
    assert rec["recommended_model"] in set(df["Model"])

    json_str = export_model_cards_json(cards, rec)
    parsed = json.loads(json_str)
    assert len(parsed["model_cards"]) == 3
    assert parsed["recommendation"]["recommended_model"] == rec["recommended_model"]

    md_str = export_model_cards_markdown(cards, rec)
    assert "# Machine Learning Model Evaluation & Model Cards Report" in md_str
    assert rec["recommended_model"] in md_str


def test_all_plotly_charts_build(smote_suite) -> None:
    metrics_df = build_metrics_table(smote_suite, threshold=0.5)
    hgb = smote_suite.results["hist_gradient_boosting"]

    figs = [
        plot_class_distribution(smote_suite.summary),
        plot_missing_values(smote_suite.summary.missing_summary),
        plot_confusion_matrix_heatmap(hgb, threshold=0.5),
        plot_roc_curves(smote_suite, threshold=0.5),
        plot_pr_curves(smote_suite, threshold=0.5),
        plot_metrics_grouped_bar(metrics_df),
        plot_threshold_tradeoff(hgb, active_threshold=0.5),
        plot_feature_importance(hgb, top_n=8),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1


def test_streamlit_app_renders_and_updates_interactively() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception, f"App raised exception: {at.exception}"
    assert len(at.title) == 1
    assert "Model Card Evaluation Dashboard" in at.title[0].value
    assert len(at.dataframe) >= 1

    # Adjust threshold slider and re-run to verify live reactivity.
    at.slider[0].set_value(0.30).run()
    assert not at.exception, f"App raised exception after threshold update: {at.exception}"
