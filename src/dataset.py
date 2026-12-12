"""Dataset loading, validation, cleaning, and provenance metadata for the Thyroid Disease dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "thyroid_sick.csv"
TARGET_COL = "Class"
POSITIVE_LABEL = "sick"
NEGATIVE_LABEL = "negative"

DATASET_CARD: dict[str, Any] = {
    "name": "Thyroid Disease Clinical Screening (UCI / OpenML 'sick')",
    "source": "Garavan Institute / UCI Machine Learning Repository (OpenML ID: 38)",
    "domain": "Healthcare Clinical Screening",
    "target_description": "Binary diagnosis of clinical thyroid sickness ('sick' = 1 vs 'negative' = 0).",
    "why_appropriate": (
        "This dataset is an authentic clinical screening benchmark exhibiting severe natural class "
        "imbalance (~6.2% positive cases, ~15:1 negative-to-positive ratio), heterogeneous feature "
        "types (hormone lab assays, binary clinical flags, referral metadata), and real-world "
        "missingness across multiple laboratory measurements (plus one 100%-missing assay, TBG, "
        "and an implausible age outlier of 455 years). Because a naive classifier predicting "
        "'negative' for every patient still achieves ~93.8% accuracy while missing 100% of sick "
        "patients, accuracy alone is dangerously misleading—making Precision, Recall, F1-score, "
        "and ROC-AUC essential for model evaluation."
    ),
    "business_context": (
        "In clinical thyroid screening, a False Negative (missing an undiagnosed thyroid condition) "
        "delays endocrine treatment and increases risk of metabolic, cardiac, or neurological "
        "complications. A False Positive triggers an unnecessary confirmatory blood panel or "
        "specialist referral, adding moderate monetary cost and patient anxiety. Model selection "
        "must therefore balance high sensitivity (Recall) with controlled Precision."
    ),
}


@dataclass(frozen=True)
class DatasetSummary:
    """Summary statistics and preprocessing audit trail for the loaded dataset."""

    raw_rows: int
    raw_cols: int
    cleaned_rows: int
    duplicates_removed: int
    implausible_ages_sanitized: int
    dropped_columns: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    negative_count: int
    positive_count: int
    positive_rate: float
    imbalance_ratio: float
    missing_summary: pd.DataFrame


def download_dataset(destination: Path = DATA_PATH) -> Path:
    """Fetch the OpenML 'sick' dataset (ID 38) and persist it as CSV."""
    from sklearn.datasets import fetch_openml

    destination.parent.mkdir(parents=True, exist_ok=True)
    bundle = fetch_openml(data_id=38, as_frame=True)
    bundle.frame.to_csv(destination, index=False)
    return destination


def load_raw_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw thyroid CSV from disk, downloading if absent."""
    if not path.exists():
        download_dataset(path)
    return pd.read_csv(path)


def prepare_dataset(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series, DatasetSummary]:
    """Load and deterministically clean the thyroid dataset without target leakage.

    Static, row-independent cleaning performed prior to splitting:
    1. Audit missingness across all raw columns.
    2. Drop 100%-missing columns (e.g., ``TBG``) and constant columns (e.g., ``TBG_measured``).
    3. Sanitize physiologically impossible ages (``age <= 0`` or ``age > 120`` -> ``NaN``)
       so extreme typos (e.g., age 455) do not distort downstream scaling; actual median
       imputation is deferred to the training-fold ``Pipeline``.
    4. Remove exact duplicate patient rows before train/test splitting so identical
       records cannot appear in both train and test sets.
    5. Encode binary target ``Class`` as ``1`` (``sick``) and ``0`` (``negative``).
    """
    raw_df = load_raw_dataset(path)
    raw_rows, raw_cols = raw_df.shape

    feature_cols_raw = [c for c in raw_df.columns if c != TARGET_COL]
    missing_counts = raw_df[feature_cols_raw].isna().sum()
    missing_pct = (missing_counts / raw_rows) * 100.0
    missing_summary = (
        pd.DataFrame(
            {
                "feature": missing_counts.index,
                "missing_count": missing_counts.values,
                "missing_pct": missing_pct.values,
                "dtype": [str(raw_df[c].dtype) for c in missing_counts.index],
            }
        )
        .sort_values("missing_count", ascending=False)
        .reset_index(drop=True)
    )

    df = raw_df.copy()

    # Sanitize physiologically impossible ages (e.g., age=455) to NaN for fold-safe imputation.
    invalid_age_mask = df["age"].notna() & ((df["age"] <= 0) | (df["age"] > 120))
    implausible_ages_sanitized = int(invalid_age_mask.sum())
    if implausible_ages_sanitized:
        df.loc[invalid_age_mask, "age"] = np.nan

    # Drop columns that are completely missing or carry zero variance.
    dropped_columns: list[str] = []
    for col in feature_cols_raw:
        if df[col].isna().all() or df[col].nunique(dropna=True) <= 1:
            dropped_columns.append(col)
    if dropped_columns:
        df = df.drop(columns=dropped_columns)

    # Deduplicate prior to stratified splitting to avoid train-test overlap leakage.
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    y = (df[TARGET_COL] == POSITIVE_LABEL).astype(int)
    y.name = TARGET_COL
    X = df.drop(columns=[TARGET_COL])

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    positive_count = int((y == 1).sum())
    negative_count = int((y == 0).sum())
    positive_rate = positive_count / len(y)
    imbalance_ratio = negative_count / positive_count

    summary = DatasetSummary(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        cleaned_rows=len(df),
        duplicates_removed=duplicates_removed,
        implausible_ages_sanitized=implausible_ages_sanitized,
        dropped_columns=dropped_columns,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        negative_count=negative_count,
        positive_count=positive_count,
        positive_rate=positive_rate,
        imbalance_ratio=imbalance_ratio,
        missing_summary=missing_summary,
    )
    return X, y, summary
