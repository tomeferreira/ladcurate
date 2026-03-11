"""
Module to compute statistics of a dataset.
"""

import pandas as pd
import problexity as pbx
import numpy as np
from typeguard import typechecked

from .models import DatasetStatistics

@typechecked
def _duplicate_rows(df: pd.DataFrame) -> tuple[int | np.integer,float]:
    return df.duplicated().sum(), (df.duplicated().sum()/len(df))*100

@typechecked
def _mising_statistics_general(df: pd.DataFrame) -> tuple[int | np.integer, float]:
    total_missing = df.isna().sum().sum()
    total_cells = df.size
    missing_percentage = (total_missing / total_cells) * 100
    return total_missing, missing_percentage

@typechecked
def _missing_statistics_per_feature(
        df: pd.DataFrame
    ) -> tuple[dict[str, int | np.integer], dict[str,float]]:
    missing_count = df.isna().sum().to_dict()
    missing_pct = ((df.isna().sum() / len(df)) * 100).to_dict()
    return missing_count, missing_pct

@typechecked
def get_categorical_features(df: pd.DataFrame, max_unique: int = 5) -> list[str]:
    categorical = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    for col in df.select_dtypes(include=["integer"]).columns:
        if df[col].nunique() <= max_unique:
            categorical.append(col)

    return categorical

@typechecked
def get_numeric_features(df: pd.DataFrame) -> list[str]:
    categorical = set(get_categorical_features(df))
    numeric = df.select_dtypes(include=["number"]).columns
    return [col for col in numeric if col not in categorical]


@typechecked
def summarize_numeric(df: pd.DataFrame, numerical_cols = list[str]) -> dict[str, dict[str, float]]:
    return (
        df[numerical_cols].describe()
        .transpose()
        .round(3)
        .to_dict(orient="index")
    )

@typechecked
def summarize_categorical(df: pd.DataFrame, categorical_cols = list[str]) -> dict:
    summary = {}
    for col in categorical_cols:
        summary[col] = {}
        summary[col]["Mode"] = df[col].mode()[0]
        summary[col]["Distinct"] = df[col].nunique()
    return summary

@typechecked
def _count_classes(df: pd.DataFrame, target: str) -> int | np.integer:
    return len(df[target].unique())

@typechecked
def _complexity_metrics(df: pd.DataFrame, target: str) -> dict[str, float]:
    x = df.drop([target],axis=1)
    y = df[target]

    cc = pbx.ComplexityCalculator()
    cc.fit(x.to_numpy(), y.to_numpy())

    metrics = list(cc._metrics())
    values = list(cc.complexity)

    return dict(zip(metrics, values))

@typechecked
def fetch_statistics(df: pd.DataFrame, target: str | None = None) -> DatasetStatistics:
    """
    Compute statistics of a dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.

    Returns
    -------
    DatasetStatistics
        Computed dataset statistics.
    """

    n_rows, n_features = df.shape

    feature_types = {
        col: dtype.name
        for col, dtype in df.dtypes.items()
    }

    mv_count, mv_percentage = _mising_statistics_general(df)

    mv_per_feature, mv_percent_per_feature = _missing_statistics_per_feature(df)

    duplicate_rows_count, duplicate_rows_percentage = _duplicate_rows(df)

    numerical_cols = get_numeric_features(df)
    if len(numerical_cols) > 0:
        numeric_summary = summarize_numeric(df,numerical_cols)
    else:
        numeric_summary = None

    categorical_cols = get_categorical_features(df)
    if len(categorical_cols) > 0:
        categorical_summary = summarize_categorical(df,categorical_cols)
    else:
        categorical_summary = None

    n_classes = None
    complexity_metrics = None
    if target is not None:
        n_classes = _count_classes(df,target)
        if df.isna().sum().sum() == 0:  # Only compute complexity if no missing values
            complexity_metrics = _complexity_metrics(df,target)


    return DatasetStatistics(
        n_rows = n_rows,
        n_features = n_features,
        feature_types = feature_types,
        missing_values_count = mv_count,
        missing_values_percentage = mv_percentage,
        duplicate_rows_count = duplicate_rows_count,
        duplicate_rows_percentage = duplicate_rows_percentage,
        missing_values_count_per_feature = mv_per_feature,
        missing_values_percentage_per_feature = mv_percent_per_feature,
        numeric_summary = numeric_summary,
        categorical_summary = categorical_summary,
        n_classes = n_classes,
        complexity_metrics = complexity_metrics,
    )
