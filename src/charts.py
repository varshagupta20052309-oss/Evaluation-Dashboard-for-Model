"""Interactive Plotly visualization builders for the ML Model Card Evaluation Dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.dataset import DatasetSummary
from src.pipeline import (
    ExperimentSuite,
    ModelEvaluationResult,
    compute_threshold_metrics,
)

MODEL_COLORS: dict[str, str] = {
    "logistic_regression": "#4F46E5",
    "random_forest": "#0D9488",
    "hist_gradient_boosting": "#D97706",
}

_PLOT_BG = "rgba(0,0,0,0)"
_GRID_COLOR = "rgba(148, 163, 184, 0.22)"
_FONT_COLOR = "#0F172A"


def _base_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply clean, consistent dashboard styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=_FONT_COLOR)),
        height=height,
        margin=dict(l=48, r=24, t=52, b=48),
        paper_bgcolor=_PLOT_BG,
        plot_bgcolor=_PLOT_BG,
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", color=_FONT_COLOR, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0.7)",
        ),
    )
    fig.update_xaxes(gridcolor=_GRID_COLOR, zeroline=False)
    fig.update_yaxes(gridcolor=_GRID_COLOR, zeroline=False)
    return fig


def plot_class_distribution(summary: DatasetSummary) -> go.Figure:
    """Visualize the imbalanced class distribution of the cleaned dataset."""
    labels = ["Negative (Healthy / Non-Sick)", "Sick (Positive Minority)"]
    counts = [summary.negative_count, summary.positive_count]
    pcts = [100.0 * c / summary.cleaned_rows for c in counts]
    colors = ["#334155", "#E11D48"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=counts,
                marker_color=colors,
                text=[f"{c:,} ({p:.2f}%)" for c, p in zip(counts, pcts)],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Patients: %{y:,}<extra></extra>",
            )
        ]
    )
    _base_layout(
        fig,
        f"Target Class Distribution (Imbalance Ratio {summary.imbalance_ratio:.1f}:1)",
        height=350,
    )
    fig.update_yaxes(title_text="Patient Records", range=[0, max(counts) * 1.18])
    return fig


def plot_missing_values(missing_summary: pd.DataFrame) -> go.Figure:
    """Visualize raw feature missingness and how each feature is handled."""
    df_miss = missing_summary[missing_summary["missing_count"] > 0].sort_values(
        "missing_pct", ascending=True
    )
    colors = [
        "#E11D48" if pct >= 99.0 else "#0284C7"
        for pct in df_miss["missing_pct"]
    ]
    actions = [
        "Dropped (100% missing)" if pct >= 99.0 else "Imputed inside Pipeline (Train-Fold)"
        for pct in df_miss["missing_pct"]
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=df_miss["missing_pct"],
                y=df_miss["feature"],
                orientation="h",
                marker_color=colors,
                text=[
                    f"{cnt:,} ({pct:.1f}%)"
                    for cnt, pct in zip(df_miss["missing_count"], df_miss["missing_pct"])
                ],
                textposition="outside",
                customdata=actions,
                hovertemplate=(
                    "<b>%{y}</b><br>Missing: %{x:.2f}%<br>Action: %{customdata}<extra></extra>"
                ),
            )
        ]
    )
    _base_layout(fig, "Missing Values Audit & Leakage-Free Handling", height=350)
    fig.update_xaxes(title_text="Missing (%)", range=[0, 122])
    fig.update_yaxes(title_text="Clinical Feature")
    return fig


def plot_confusion_matrix_heatmap(
    res: ModelEvaluationResult,
    threshold: float = 0.5,
) -> go.Figure:
    """Render an interactive 2x2 confusion matrix heatmap for a single model."""
    tm = compute_threshold_metrics(res.y_test, res.y_prob, threshold=threshold)
    # Row 0 = Actual Negative [TN, FP]; Row 1 = Actual Sick [FN, TP]
    z = np.array([[tm.tn, tm.fp], [tm.fn, tm.tp]], dtype=float)
    row_sums = z.sum(axis=1, keepdims=True)
    z_norm = np.divide(z, row_sums, out=np.zeros_like(z), where=row_sums > 0)

    cell_roles = [["True Negative (TN)", "False Positive (FP)"], ["False Negative (FN)", "True Positive (TP)"]]
    short_roles = [["TN", "FP"], ["FN", "TP"]]
    clinical_meanings = [
        ["Correctly cleared healthy patient", "Healthy patient flagged for confirmatory lab"],
        ["Missed sick patient (delayed care)", "Correctly detected sick patient"],
    ]

    annotations = []
    for i in range(2):
        for j in range(2):
            val = int(z[i, j])
            pct = z_norm[i, j] * 100.0
            is_dark = z_norm[i, j] > 0.55
            font_color = "#FFFFFF" if is_dark else "#0F172A"
            annotations.append(
                dict(
                    x=j,
                    y=i,
                    text=f"<b>{short_roles[i][j]}: {val}</b><br>({pct:.1f}%)",
                    showarrow=False,
                    font=dict(color=font_color, size=13),
                )
            )

    hover_text = [
        [
            f"<b>{cell_roles[i][j]}</b><br>Count: {int(z[i, j])}<br>"
            f"Share of actual class: {z_norm[i, j]:.1%}<br>{clinical_meanings[i][j]}"
            for j in range(2)
        ]
        for i in range(2)
    ]

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z_norm,
                x=["Predicted: Negative", "Predicted: Sick"],
                y=["Actual: Negative", "Actual: Sick"],
                colorscale=[[0.0, "#F1F5F9"], [0.5, "#38BDF8"], [1.0, "#0F766E"]],
                zmin=0.0,
                zmax=1.0,
                showscale=False,
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
            )
        ]
    )
    _base_layout(
        fig,
        f"{res.display_name} — Confusion Matrix (t={threshold:.2f})",
        height=340,
    )
    fig.update_layout(annotations=annotations, margin=dict(l=90, r=24, t=54, b=48))
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_roc_curves(suite: ExperimentSuite, threshold: float = 0.5) -> go.Figure:
    """Plot ROC curves for all models with operating-point markers at the active threshold."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.500)",
            line=dict(color="#94A3B8", dash="dash", width=1.5),
            hoverinfo="skip",
        )
    )

    for model_key, res in suite.results.items():
        color = MODEL_COLORS.get(model_key, "#334155")
        fig.add_trace(
            go.Scatter(
                x=res.fpr,
                y=res.tpr,
                mode="lines",
                name=f"{res.display_name} (AUC = {res.roc_auc:.4f})",
                line=dict(color=color, width=2.6),
                hovertemplate=(
                    f"<b>{res.display_name}</b><br>"
                    "FPR: %{x:.3f}<br>TPR (Recall): %{y:.3f}<extra></extra>"
                ),
            )
        )
        tm = compute_threshold_metrics(res.y_test, res.y_prob, threshold=threshold)
        op_fpr = tm.fp / (tm.fp + tm.tn) if (tm.fp + tm.tn) > 0 else 0.0
        fig.add_trace(
            go.Scatter(
                x=[op_fpr],
                y=[tm.recall],
                mode="markers",
                name=f"{res.display_name} @ {threshold:.2f}",
                marker=dict(color=color, size=10, symbol="diamond", line=dict(color="#FFFFFF", width=1.5)),
                showlegend=False,
                hovertemplate=(
                    f"<b>{res.display_name} @ t={threshold:.2f}</b><br>"
                    f"FPR: {op_fpr:.3f}<br>Recall (TPR): {tm.recall:.3f}<br>"
                    f"Precision: {tm.precision:.3f}<extra></extra>"
                ),
            )
        )

    _base_layout(fig, "ROC Curve Comparison (with Active Threshold Markers ◆)", height=430)
    fig.update_xaxes(title_text="False Positive Rate (1 - Specificity)", range=[-0.02, 1.02])
    fig.update_yaxes(title_text="True Positive Rate (Recall)", range=[-0.02, 1.04])
    return fig


def plot_pr_curves(suite: ExperimentSuite, threshold: float = 0.5) -> go.Figure:
    """Plot Precision-Recall curves for all models (essential under class imbalance)."""
    fig = go.Figure()
    prevalence = suite.test_positive_count / suite.test_count
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[prevalence, prevalence],
            mode="lines",
            name=f"No-Skill Baseline (Prevalence = {prevalence:.3f})",
            line=dict(color="#94A3B8", dash="dash", width=1.5),
            hoverinfo="skip",
        )
    )

    for model_key, res in suite.results.items():
        color = MODEL_COLORS.get(model_key, "#334155")
        fig.add_trace(
            go.Scatter(
                x=res.pr_recall,
                y=res.pr_precision,
                mode="lines",
                name=f"{res.display_name} (PR-AUC = {res.pr_auc:.4f})",
                line=dict(color=color, width=2.6),
                hovertemplate=(
                    f"<b>{res.display_name}</b><br>"
                    "Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>"
                ),
            )
        )
        tm = compute_threshold_metrics(res.y_test, res.y_prob, threshold=threshold)
        fig.add_trace(
            go.Scatter(
                x=[tm.recall],
                y=[tm.precision],
                mode="markers",
                marker=dict(color=color, size=10, symbol="diamond", line=dict(color="#FFFFFF", width=1.5)),
                showlegend=False,
                hovertemplate=(
                    f"<b>{res.display_name} @ t={threshold:.2f}</b><br>"
                    f"Recall: {tm.recall:.3f}<br>Precision: {tm.precision:.3f}<extra></extra>"
                ),
            )
        )

    _base_layout(fig, "Precision-Recall Curve Comparison (with Active Threshold ◆)", height=430)
    fig.update_xaxes(title_text="Recall (Sensitivity)", range=[-0.02, 1.02])
    fig.update_yaxes(title_text="Precision (Positive Predictive Value)", range=[-0.02, 1.04])
    return fig


def plot_metrics_grouped_bar(metrics_df: pd.DataFrame) -> go.Figure:
    """Plot a grouped bar chart comparing Precision, Recall, F1, ROC-AUC, and PR-AUC."""
    metric_cols = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    palette = ["#0284C7", "#E11D48", "#0D9488", "#4F46E5", "#D97706"]

    fig = go.Figure()
    for col, color in zip(metric_cols, palette):
        fig.add_trace(
            go.Bar(
                name=col,
                x=metrics_df["Model"],
                y=metrics_df[col],
                marker_color=color,
                text=[f"{v:.3f}" for v in metrics_df[col]],
                textposition="outside",
                hovertemplate=f"<b>%{{x}}</b><br>{col}: %{{y:.4f}}<extra></extra>",
            )
        )

    _base_layout(fig, "Model Performance Comparison Across Evaluation Metrics", height=400)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Score", range=[0, 1.15])
    return fig


def plot_threshold_tradeoff(
    res: ModelEvaluationResult,
    active_threshold: float = 0.5,
) -> go.Figure:
    """Plot Precision, Recall, and F1-Score across decision thresholds for a model."""
    thresholds = np.linspace(0.05, 0.95, 37)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        tm = compute_threshold_metrics(res.y_test, res.y_prob, threshold=float(t))
        precisions.append(tm.precision)
        recalls.append(tm.recall)
        f1s.append(tm.f1)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=thresholds, y=precisions, mode="lines", name="Precision", line=dict(color="#0284C7", width=2.4))
    )
    fig.add_trace(
        go.Scatter(x=thresholds, y=recalls, mode="lines", name="Recall", line=dict(color="#E11D48", width=2.4))
    )
    fig.add_trace(
        go.Scatter(x=thresholds, y=f1s, mode="lines", name="F1-Score", line=dict(color="#0D9488", width=2.8))
    )
    fig.add_vline(
        x=active_threshold,
        line_dash="dash",
        line_color="#0F172A",
        annotation_text=f"Active t = {active_threshold:.2f}",
        annotation_position="top right",
    )

    _base_layout(fig, f"{res.display_name} — Threshold Sensitivity Curve", height=360)
    fig.update_xaxes(title_text="Decision Threshold (Positive Probability Cutoff)")
    fig.update_yaxes(title_text="Metric Score", range=[0, 1.05])
    return fig


def plot_feature_importance(res: ModelEvaluationResult, top_n: int = 10) -> go.Figure:
    """Plot top-N permutation feature importances (mean ROC-AUC drop)."""
    top_df = res.feature_importances.head(top_n).sort_values("importance_mean", ascending=True)
    color = MODEL_COLORS.get(res.model_key, "#0D9488")

    fig = go.Figure(
        data=[
            go.Bar(
                x=top_df["importance_mean"],
                y=top_df["feature"],
                orientation="h",
                marker_color=color,
                error_x=dict(type="data", array=top_df["importance_std"], visible=True),
                hovertemplate=(
                    "<b>%{y}</b><br>Mean ROC-AUC drop: %{x:.4f}<extra></extra>"
                ),
            )
        ]
    )
    _base_layout(fig, f"{res.display_name} — Top {top_n} Clinical Drivers (Permutation Importance)", height=360)
    fig.update_xaxes(title_text="Mean ROC-AUC Drop When Permuted")
    fig.update_yaxes(title_text="Feature")
    return fig
