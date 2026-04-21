from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class ScaleStats:
    min_vals: np.ndarray
    span_vals: np.ndarray


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clip_outliers_iqr(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        series = pd.to_numeric(out[col], errors="coerce")
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        out[col] = series.clip(lower=low, upper=high)
    return out


def fill_missing(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train_df.copy()
    test = test_df.copy()

    num_cols = train.select_dtypes(include=[np.number]).columns
    cat_cols = train.select_dtypes(exclude=[np.number]).columns

    for col in num_cols:
        val = train[col].median()
        train[col] = train[col].fillna(val)
        if col in test.columns:
            test[col] = test[col].fillna(val)

    for col in cat_cols:
        mode_vals = train[col].mode(dropna=True)
        fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
        train[col] = train[col].fillna(fill_val)
        if col in test.columns:
            test[col] = test[col].fillna(fill_val)

    return train, test


def one_hot_align(train_df: pd.DataFrame, test_df: pd.DataFrame, label_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train_df.copy()
    test = test_df.copy()

    cat_cols = [
        col for col in train.columns
        if col != label_col and (train[col].dtype == object or str(train[col].dtype).startswith("category"))
    ]

    train = pd.get_dummies(train, columns=cat_cols, drop_first=True)
    test = pd.get_dummies(test, columns=cat_cols, drop_first=True)

    feature_cols = [c for c in train.columns if c != label_col]
    test = test.reindex(columns=feature_cols + [label_col], fill_value=0)
    return train, test


def fit_minmax(train_x: np.ndarray) -> ScaleStats:
    min_vals = train_x.min(axis=0)
    max_vals = train_x.max(axis=0)
    span_vals = max_vals - min_vals
    span_vals[span_vals == 0.0] = 1.0
    return ScaleStats(min_vals=min_vals, span_vals=span_vals)


def transform_minmax(x: np.ndarray, stats: ScaleStats) -> np.ndarray:
    return (x - stats.min_vals) / stats.span_vals
