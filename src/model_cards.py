"""Structured Model Cards, dynamic comparison analysis, and report export utilities."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.dataset import DATASET_CARD
from src.pipeline import (
    IMBALANCE_STRATEGIES,
    MODEL_METADATA,
    ExperimentSuite,
    ModelEvaluationResult,
    ThresholdMetrics,
    compute_threshold_metrics,
)


def build_metrics_table(
    suite: ExperimentSuite,
    threshold: float = 0.5,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> pd.DataFrame:
    """Compile a comparison table of all models evaluated on the shared test set."""
    rows: list[dict[str, Any]] = []
    for model_key, res in suite.results.items():
        tm = compute_threshold_metrics(res.y_test, res.y_prob, threshold=threshold)
        cv_auc_mean, cv_auc_std = res.cv_metrics["roc_auc"]
        cv_f1_mean, cv_f1_std = res.cv_metrics["f1"]
        expected_cost = tm.fn * fn_cost + tm.fp * fp_cost
        rows.append(
            {
                "model_key": model_key,
                "Model": res.display_name,
                "Family": res.family,
                "Precision": tm.precision,
                "Recall": tm.recall,
                "F1-Score": tm.f1,
                "ROC-AUC": res.roc_auc,
                "PR-AUC": res.pr_auc,
                "Specificity": tm.specificity,
                "Accuracy": tm.accuracy,
                "TP": tm.tp,
                "FP": tm.fp,
                "FN": tm.fn,
                "TN": tm.tn,
                "Clinical Cost": expected_cost,
                "CV ROC-AUC": f"{cv_auc_mean:.3f} ± {cv_auc_std:.3f}",
                "CV F1": f"{cv_f1_mean:.3f} ± {cv_f1_std:.3f}",
            }
        )
    df = pd.DataFrame(rows).sort_values(
        by=["F1-Score", "ROC-AUC"], ascending=[False, False]
    )
    return df.reset_index(drop=True)


def _model_strengths_and_weaknesses(
    res: ModelEvaluationResult,
    tm: ThresholdMetrics,
    best_f1_key: str,
    best_auc_key: str,
) -> tuple[list[str], list[str]]:
    """Generate evidence-based strengths and weaknesses from actual test metrics."""
    strengths: list[str] = []
    weaknesses: list[str] = []

    if res.model_key == "logistic_regression":
        strengths.append(
            "Fully transparent linear log-odds structure; clinicians can inspect exact directional feature effects."
        )
        strengths.append("Fast training and low inference latency with calibrated linear probabilities.")
        if tm.recall >= 0.80:
            strengths.append(
                f"Achieves strong sensitivity (Recall = {tm.recall:.3f}, catching {tm.tp}/{tm.tp + tm.fn} sick cases)."
            )
        if tm.precision < 0.60:
            weaknesses.append(
                f"Low Precision ({tm.precision:.3f}, {tm.fp} false alarms) because a single linear hyperplane cannot separate non-linear hormone thresholds cleanly under class balancing."
            )
        if tm.recall < 0.70:
            weaknesses.append(
                f"Under-detects positive cases (Recall = {tm.recall:.3f}, missing {tm.fn} sick patients) when linear decision boundaries favor the majority class."
            )
        weaknesses.append("Cannot capture multiplicative interactions between T3, TT4, FTI, and TSH without manual feature engineering.")

    elif res.model_key == "random_forest":
        strengths.append(
            f"Strong discriminative ranking (ROC-AUC = {res.roc_auc:.4f}, PR-AUC = {res.pr_auc:.4f}) via bootstrapped tree averaging."
        )
        strengths.append("Captures non-linear hormone cutoffs (e.g., suppressed T3/FTI regimes) and resists outliers naturally.")
        if tm.precision >= 0.80:
            strengths.append(
                f"Maintains high Precision ({tm.precision:.3f}) with only {tm.fp} false positives, avoiding alert fatigue."
            )
        if tm.recall < 0.85:
            weaknesses.append(
                f"Moderate sensitivity at threshold {tm.threshold:.2f} (Recall = {tm.recall:.3f}, {tm.fn} missed sick cases); lowering the threshold improves screening recall."
            )
        else:
            weaknesses.append("Ensemble of 200 trees is less directly interpretable than a linear scorecard and requires post-hoc feature attribution.")

    elif res.model_key == "hist_gradient_boosting":
        strengths.append(
            f"High overall ranking and calibration quality (ROC-AUC = {res.roc_auc:.4f}, PR-AUC = {res.pr_auc:.4f})."
        )
        strengths.append("Sequential gradient boosting isolates subtle boundary cases in imbalanced clinical cohorts.")
        if res.model_key == best_f1_key:
            strengths.append(
                f"Best overall Precision-Recall balance (F1 = {tm.f1:.3f}: Precision {tm.precision:.3f}, Recall {tm.recall:.3f})."
            )
        if tm.fn > 0:
            weaknesses.append(
                f"Still produces {tm.fn} False Negatives and {tm.fp} False Positives at cutoff {tm.threshold:.2f}; clinical deployment requires threshold calibration."
            )
        weaknesses.append("Higher model complexity with sensitivity to learning rate/depth tuning on small cohorts.")

    if res.model_key == best_auc_key and res.model_key != "logistic_regression":
        strengths.append(f"Top threshold-independent ranking power across all evaluated models (ROC-AUC = {res.roc_auc:.4f}).")

    return strengths, weaknesses


def build_model_cards(
    suite: ExperimentSuite,
    threshold: float = 0.5,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> list[dict[str, Any]]:
    """Build structured Model Cards for every classifier in the experiment suite."""
    metrics_df = build_metrics_table(suite, threshold=threshold, fn_cost=fn_cost, fp_cost=fp_cost)
    best_f1_key = str(metrics_df.iloc[0]["model_key"])
    best_auc_key = str(metrics_df.sort_values("ROC-AUC", ascending=False).iloc[0]["model_key"])

    strat_info = IMBALANCE_STRATEGIES[suite.imbalance_strategy]
    cards: list[dict[str, Any]] = []

    for model_key, res in suite.results.items():
        tm = compute_threshold_metrics(res.y_test, res.y_prob, threshold=threshold)
        strengths, weaknesses = _model_strengths_and_weaknesses(
            res, tm, best_f1_key=best_f1_key, best_auc_key=best_auc_key
        )
        top_features = res.feature_importances.head(5).to_dict(orient="records")
        expected_cost = tm.fn * fn_cost + tm.fp * fp_cost

        cards.append(
            {
                "model_key": model_key,
                "model_name": res.display_name,
                "family": res.family,
                "architecture_summary": MODEL_METADATA[model_key]["summary"],
                "hyperparameters": res.hyperparameters,
                "imbalance_strategy": strat_info["label"],
                "imbalance_details": strat_info["description"],
                "intended_use": (
                    "Clinical decision-support triage for flagging patients at elevated risk of "
                    "thyroid sickness for confirmatory endocrine laboratory review. Not intended "
                    "for autonomous diagnosis without clinician oversight."
                ),
                "training_data": {
                    "dataset": DATASET_CARD["name"],
                    "train_samples": suite.train_size,
                    "train_positives": suite.train_positive_count,
                    "test_samples": suite.test_count,
                    "test_positives": suite.test_positive_count,
                    "preprocessing": (
                        "Dropped 100%-missing TBG and constant TBG_measured; sanitized impossible age "
                        "(>120 -> NaN); deduplicated 61 rows before stratified split; fold-safe median "
                        "imputation + StandardScaler (numeric) and 'Missing' fill + OneHotEncoder (categorical)."
                    ),
                },
                "metrics": {
                    "threshold": round(tm.threshold, 3),
                    "precision": round(tm.precision, 4),
                    "recall": round(tm.recall, 4),
                    "f1_score": round(tm.f1, 4),
                    "roc_auc": round(res.roc_auc, 4),
                    "pr_auc": round(res.pr_auc, 4),
                    "specificity": round(tm.specificity, 4),
                    "accuracy": round(tm.accuracy, 4),
                    "confusion_matrix": {"tn": tm.tn, "fp": tm.fp, "fn": tm.fn, "tp": tm.tp},
                    "expected_clinical_cost": round(expected_cost, 2),
                    "cv_roc_auc": {
                        "mean": round(res.cv_metrics["roc_auc"][0], 4),
                        "std": round(res.cv_metrics["roc_auc"][1], 4),
                    },
                    "cv_f1": {
                        "mean": round(res.cv_metrics["f1"][0], 4),
                        "std": round(res.cv_metrics["f1"][1], 4),
                    },
                },
                "top_features": top_features,
                "strengths": strengths,
                "weaknesses": weaknesses,
                "tradeoff_notes": (
                    f"At threshold {tm.threshold:.2f}, this model catches {tm.tp} of {tm.tp + tm.fn} "
                    f"sick patients (Recall {tm.recall:.1%}), misses {tm.fn} sick patients (False Negatives), "
                    f"and flags {tm.fp} healthy patients for follow-up (False Positives), yielding an "
                    f"expected triage cost of {expected_cost:.1f} units (weights: FN={fn_cost:.1f}, FP={fp_cost:.1f})."
                ),
                "ethical_and_clinical_limitations": (
                    "Trained on historical Garavan Institute clinical referrals (~6.2% prevalence). "
                    "External clinics with different referral populations, assay calibrations, or "
                    "missingness patterns require local probability calibration and prospective validation."
                ),
            }
        )
    return cards


def generate_recommendation(
    suite: ExperimentSuite,
    threshold: float = 0.5,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> dict[str, Any]:
    """Generate a data-driven model selection recommendation from actual test metrics."""
    df = build_metrics_table(suite, threshold=threshold, fn_cost=fn_cost, fp_cost=fp_cost)

    # Rank primarily by lowest clinical cost, breaking ties with higher F1 and ROC-AUC.
    ranked = df.sort_values(
        by=["Clinical Cost", "F1-Score", "ROC-AUC"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    winner = ranked.iloc[0]
    runner_up = ranked.iloc[1]
    best_f1 = df.sort_values(by=["F1-Score", "ROC-AUC"], ascending=[False, False]).iloc[0]
    best_auc = df.sort_values(by="ROC-AUC", ascending=False).iloc[0]
    best_recall = df.sort_values(by=["Recall", "F1-Score"], ascending=[False, False]).iloc[0]

    strat_label = IMBALANCE_STRATEGIES[suite.imbalance_strategy]["label"]
    naive_accuracy = 1.0 - (suite.test_positive_count / suite.test_count)

    rationale = (
        f"Under **{strat_label}** at decision threshold **{threshold:.2f}** (with clinical cost "
        f"weights FN={fn_cost:.1f}x vs FP={fp_cost:.1f}x), **{winner['Model']}** achieves the lowest "
        f"expected clinical triage cost (**{winner['Clinical Cost']:.1f}** units) with "
        f"**F1 = {winner['F1-Score']:.3f}**, **Precision = {winner['Precision']:.3f}**, "
        f"**Recall = {winner['Recall']:.3f}**, and **ROC-AUC = {winner['ROC-AUC']:.4f}**. "
        f"On the {suite.test_count} held-out test patients ({suite.test_positive_count} sick, "
        f"{suite.test_count - suite.test_positive_count} negative), it correctly identifies "
        f"**{int(winner['TP'])}** sick cases while keeping missed diagnoses to **{int(winner['FN'])}** "
        f"and false alarms to **{int(winner['FP'])}**."
    )

    comparison_note = (
        f"Compared against runner-up **{runner_up['Model']}** (Cost={runner_up['Clinical Cost']:.1f}, "
        f"F1={runner_up['F1-Score']:.3f}, Recall={runner_up['Recall']:.3f}, "
        f"Precision={runner_up['Precision']:.3f}, ROC-AUC={runner_up['ROC-AUC']:.4f}), "
        f"notice why accuracy alone is unreliable: a trivial all-negative classifier scores "
        f"**{naive_accuracy:.1%}** accuracy while achieving **0.000** Recall and **0.000** F1."
    )

    tradeoff_guidance = (
        f"**False Negative vs. False Positive Trade-off:** In thyroid screening, missing a sick "
        f"patient (FN = {int(winner['FN'])} for {winner['Model']}) delays endocrine care, whereas "
        f"a False Positive (FP = {int(winner['FP'])}) only triggers a confirmatory blood panel. "
        f"If maximizing sensitivity is paramount, **{best_recall['Model']}** reaches the highest "
        f"Recall (**{best_recall['Recall']:.3f}**, FN={int(best_recall['FN'])}). For threshold-free "
        f"risk ranking across the full score spectrum, **{best_auc['Model']}** leads with "
        f"**ROC-AUC = {best_auc['ROC-AUC']:.4f}**."
    )

    return {
        "recommended_model": str(winner["Model"]),
        "recommended_key": str(winner["model_key"]),
        "best_f1_model": str(best_f1["Model"]),
        "best_auc_model": str(best_auc["Model"]),
        "best_recall_model": str(best_recall["Model"]),
        "winner_metrics": winner.to_dict(),
        "rationale": rationale,
        "comparison_note": comparison_note,
        "tradeoff_guidance": tradeoff_guidance,
    }


def export_model_cards_json(
    cards: list[dict[str, Any]],
    recommendation: dict[str, Any],
) -> str:
    """Serialize Model Cards and selection recommendation to formatted JSON."""
    payload = {
        "dataset_card": DATASET_CARD,
        "recommendation": {
            "recommended_model": recommendation["recommended_model"],
            "best_f1_model": recommendation["best_f1_model"],
            "best_auc_model": recommendation["best_auc_model"],
            "best_recall_model": recommendation["best_recall_model"],
            "rationale": recommendation["rationale"],
            "tradeoff_guidance": recommendation["tradeoff_guidance"],
        },
        "model_cards": cards,
    }
    return json.dumps(payload, indent=2, default=str)


def export_model_cards_markdown(
    cards: list[dict[str, Any]],
    recommendation: dict[str, Any],
) -> str:
    """Render a clean Markdown Model Card report suitable for governance documentation."""
    lines = [
        "# Machine Learning Model Evaluation & Model Cards Report",
        "",
        f"## Dataset: {DATASET_CARD['name']}",
        f"- **Source:** {DATASET_CARD['source']}",
        f"- **Domain:** {DATASET_CARD['domain']}",
        f"- **Why Appropriate:** {DATASET_CARD['why_appropriate']}",
        "",
        "## Executive Recommendation",
        f"- **Recommended Model:** {recommendation['recommended_model']}",
        f"- {recommendation['rationale']}",
        f"- {recommendation['comparison_note']}",
        f"- {recommendation['tradeoff_guidance']}",
        "",
        "## Individual Model Cards",
    ]
    for card in cards:
        m = card["metrics"]
        cm = m["confusion_matrix"]
        lines.extend(
            [
                "",
                f"### {card['model_name']} ({card['family']})",
                f"- **Imbalance Strategy:** {card['imbalance_strategy']}",
                f"- **Hyperparameters:** `{card['hyperparameters']}`",
                f"- **Intended Use:** {card['intended_use']}",
                (
                    f"- **Test Metrics (@ threshold {m['threshold']:.2f}):** "
                    f"Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, "
                    f"F1={m['f1_score']:.4f}, ROC-AUC={m['roc_auc']:.4f}, "
                    f"PR-AUC={m['pr_auc']:.4f}, Specificity={m['specificity']:.4f}"
                ),
                f"- **Confusion Matrix:** TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']}, TN={cm['tn']}",
                f"- **5-Fold CV:** ROC-AUC={m['cv_roc_auc']['mean']:.4f} ± {m['cv_roc_auc']['std']:.4f}, F1={m['cv_f1']['mean']:.4f} ± {m['cv_f1']['std']:.4f}",
                "- **Strengths:** " + "; ".join(card["strengths"]),
                "- **Weaknesses:** " + "; ".join(card["weaknesses"]),
                f"- **Trade-off Analysis:** {card['tradeoff_notes']}",
                f"- **Limitations:** {card['ethical_and_clinical_limitations']}",
            ]
        )
    return "\n".join(lines)
