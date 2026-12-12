"""Leakage-free preprocessing, imbalance handling, model training, and evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.dataset import DatasetSummary, prepare_dataset

IMBALANCE_STRATEGIES: dict[str, dict[str, str]] = {
    "smote": {
        "label": "SMOTE Oversampling (Train-Fold Only)",
        "description": (
            "Synthesizes minority-class training examples inside the pipeline after "
            "preprocessing. Test data and CV validation folds are never resampled."
        ),
    },
    "class_weight": {
        "label": "Class-Weighted Loss (Balanced)",
        "description": (
            "Applies inverse class-frequency weights during training (class_weight='balanced') "
            "without altering sample counts."
        ),
    },
    "undersample": {
        "label": "Random Undersampling (Train-Fold Only)",
        "description": (
            "Randomly subsamples the majority class inside the training fold to achieve a 1:1 "
            "class balance."
        ),
    },
    "none": {
        "label": "No Imbalance Handling (Baseline)",
        "description": (
            "Standard unweighted training on the imbalanced distribution. Useful as a reference "
            "baseline to demonstrate minority-class recall degradation."
        ),
    },
}

MODEL_METADATA: dict[str, dict[str, str]] = {
    "logistic_regression": {
        "display_name": "Logistic Regression",
        "family": "Linear Classifier (L2-Regularized)",
        "hyperparameters": "L2 regularization (default alpha=1.0), solver='lbfgs', max_iter=1000",
        "summary": "Interpretable linear decision boundary over standardized features and one-hot flags.",
    },
    "random_forest": {
        "display_name": "Random Forest",
        "family": "Bagged Decision Tree Ensemble",
        "hyperparameters": "n_estimators=200, min_samples_leaf=2, max_features='sqrt'",
        "summary": "Non-linear ensemble of bootstrapped trees capturing feature interactions and thresholds.",
    },
    "hist_gradient_boosting": {
        "display_name": "HistGradientBoosting",
        "family": "Histogram Gradient-Boosted Trees",
        "hyperparameters": "max_iter=150, learning_rate=0.06, max_depth=5",
        "summary": "Sequential boosting correcting residual classification errors on clinical non-linearities.",
    },
}


@dataclass
class ThresholdMetrics:
    """Classification metrics evaluated at a specific probability threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    specificity: float
    accuracy: float
    tn: int
    fp: int
    fn: int
    tp: int


@dataclass
class ModelEvaluationResult:
    """Complete evaluation outputs for a single trained classifier."""

    model_key: str
    display_name: str
    family: str
    hyperparameters: str
    imbalance_strategy: str
    pipeline: ImbPipeline
    y_test: np.ndarray
    y_prob: np.ndarray
    roc_auc: float
    pr_auc: float
    fpr: np.ndarray
    tpr: np.ndarray
    roc_thresholds: np.ndarray
    pr_precision: np.ndarray
    pr_recall: np.ndarray
    pr_thresholds: np.ndarray
    cv_metrics: dict[str, tuple[float, float]]
    feature_importances: pd.DataFrame
    default_metrics: ThresholdMetrics


@dataclass
class ExperimentSuite:
    """All outputs from a multi-model evaluation run on a shared test set."""

    summary: DatasetSummary
    imbalance_strategy: str
    test_size: float
    random_state: int
    train_size: int
    test_count: int
    train_positive_count: int
    test_positive_count: int
    results: dict[str, ModelEvaluationResult]


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer with fold-safe imputation, scaling, and encoding."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    drop="if_binary",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def _build_classifier(
    model_key: str,
    use_balanced_weights: bool,
    random_state: int,
) -> Any:
    """Instantiate one of the supported scikit-learn classifiers."""
    class_weight = "balanced" if use_balanced_weights else None
    if model_key == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=random_state,
        )
    if model_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=1,
        )
    if model_key == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.06,
            max_depth=5,
            class_weight=class_weight,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model key: {model_key}")


def build_model_pipeline(
    model_key: str,
    numeric_features: list[str],
    categorical_features: list[str],
    imbalance_strategy: str = "smote",
    random_state: int = 42,
) -> ImbPipeline:
    """Construct an imbalanced-learn Pipeline ensuring zero data leakage."""
    if imbalance_strategy not in IMBALANCE_STRATEGIES:
        raise ValueError(f"Unsupported imbalance strategy: {imbalance_strategy}")

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]

    if imbalance_strategy == "smote":
        steps.append(("sampler", SMOTE(random_state=random_state)))
    elif imbalance_strategy == "undersample":
        steps.append(("sampler", RandomUnderSampler(random_state=random_state)))

    use_balanced = imbalance_strategy == "class_weight"
    classifier = _build_classifier(model_key, use_balanced, random_state)
    steps.append(("classifier", classifier))
    return ImbPipeline(steps=steps)


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> ThresholdMetrics:
    """Compute binary classification metrics and confusion matrix at a probability cutoff."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return ThresholdMetrics(
        threshold=float(threshold),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        specificity=specificity,
        accuracy=float(accuracy_score(y_true, y_pred)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def run_evaluation_suite(
    imbalance_strategy: str = "smote",
    test_size: float = 0.25,
    random_state: int = 42,
    cv_folds: int = 5,
) -> ExperimentSuite:
    """Prepare data, train all models with identical splits, and compute evaluation metrics."""
    X, y, summary = prepare_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }

    y_test_arr = y_test.to_numpy()
    results: dict[str, ModelEvaluationResult] = {}

    for model_key, meta in MODEL_METADATA.items():
        pipeline = build_model_pipeline(
            model_key=model_key,
            numeric_features=summary.numeric_features,
            categorical_features=summary.categorical_features,
            imbalance_strategy=imbalance_strategy,
            random_state=random_state,
        )

        # Cross-validate the full pipeline on training data only (imputation + resampling inside each fold).
        cv_raw = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        cv_metrics = {
            metric_name: (
                float(np.mean(cv_raw[f"test_{metric_name}"])),
                float(np.std(cv_raw[f"test_{metric_name}"])),
            )
            for metric_name in scoring
        }

        # Fit final pipeline on the full training split and evaluate on the shared test split.
        pipeline.fit(X_train, y_train)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        roc_auc = float(roc_auc_score(y_test_arr, y_prob))
        pr_auc = float(average_precision_score(y_test_arr, y_prob))
        fpr, tpr, roc_thresholds = roc_curve(y_test_arr, y_prob)
        pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_test_arr, y_prob)
        default_metrics = compute_threshold_metrics(y_test_arr, y_prob, threshold=0.5)

        perm = permutation_importance(
            pipeline,
            X_test,
            y_test_arr,
            n_repeats=3,
            scoring="roc_auc",
            random_state=random_state,
            n_jobs=1,
        )
        importance_df = (
            pd.DataFrame(
                {
                    "feature": X_test.columns,
                    "importance_mean": perm.importances_mean,
                    "importance_std": perm.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )

        results[model_key] = ModelEvaluationResult(
            model_key=model_key,
            display_name=meta["display_name"],
            family=meta["family"],
            hyperparameters=meta["hyperparameters"],
            imbalance_strategy=imbalance_strategy,
            pipeline=pipeline,
            y_test=y_test_arr,
            y_prob=y_prob,
            roc_auc=roc_auc,
            pr_auc=pr_auc,
            fpr=fpr,
            tpr=tpr,
            roc_thresholds=roc_thresholds,
            pr_precision=pr_precision,
            pr_recall=pr_recall,
            pr_thresholds=pr_thresholds,
            cv_metrics=cv_metrics,
            feature_importances=importance_df,
            default_metrics=default_metrics,
        )

    return ExperimentSuite(
        summary=summary,
        imbalance_strategy=imbalance_strategy,
        test_size=test_size,
        random_state=random_state,
        train_size=len(X_train),
        test_count=len(X_test),
        train_positive_count=int(y_train.sum()),
        test_positive_count=int(y_test.sum()),
        results=results,
    )
