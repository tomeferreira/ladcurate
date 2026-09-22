"""
Module containing helper functions for data curation tasks.
"""
import os
import yaml
import pandas as pd
from typeguard import typechecked

@typechecked
def load_config() -> dict:
    """
    Loads the configuration from a YAML file located in the resources directory.

    Returns:
        dict: The configuration loaded from the YAML file.
    """
    path = os.path.join("src","curatedata","resources","config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config

@typechecked
def get_categorical_features(
    df: pd.DataFrame,
    max_unique: int = 5,
    dtype: dict | None = None
) -> list[str]:
    """
    Returns a list of categorical features in the DataFrame based on \
        the provided dtype or inferred from the data.

    Args:
        df (pd.DataFrame): The DataFrame to analyze.
        max_unique (int): Maximum number of unique values for an integer column \
            to be considered categorical (default = 5).
        dtype (dict | None): Optional dictionary specifying the data types of columns.
    Returns:
        list[str]: List of categorical feature names.
    """
    if dtype is not None:
        categorical = []
        for col, col_content in dtype.items():
            if col_content.get("type") in ["Categorical", "Binary"]:
                if col not in df.columns:
                    continue
                categorical.append(col)
    else:
        categorical = df.select_dtypes(
            include=["object", "category", "string", "bool"]
        ).columns.tolist()

        for col in df.select_dtypes(include=["integer"]).columns:
            if df[col].nunique() <= max_unique:
                categorical.append(col)

    return categorical

@typechecked
def get_numeric_features(
    df: pd.DataFrame,
    max_unique: int = 5,
    dtype: dict | None = None
) -> list[str]:
    """
    Returns a list of numeric features in the DataFrame that are not considered categorical.

    Args:
        df (pd.DataFrame): The DataFrame to analyze.
        max_unique (int): Maximum number of unique values for an integer column \
            to be considered categorical (default = 5).
        dtype (dict | None): Optional dictionary specifying the data types of columns.
    Returns:
        list[str]: List of numeric feature names.
    """
    categorical = set(get_categorical_features(df, max_unique=max_unique, dtype=dtype))
    numeric = df.select_dtypes(include=["number"]).columns
    return [col for col in numeric if col not in categorical]

@typechecked
def sort_patterns_by_occurrence(context_checking_results: list) -> list:
    """
    Sorts a list of pattern results based on the occurrence of patterns.

    Args:
        context_checking_results (list): List of dictionaries containing pattern results.
    Returns:
        list: Sorted list of pattern results based on occurrence.
    """
    occurrence_order = {"FREQUENT": 0, "INFREQUENT": 1}

    return sorted(
        context_checking_results,
        key=lambda item: occurrence_order[item["occurrence"]]
    )

@typechecked
def get_correlation_alerts(corr_df: pd.DataFrame, threshold: float = 0.5) -> list:
    """
    Extract high-correlation alerts from a correlation matrix (DataFrame).

    Args:
        corr_df (pd.DataFrame): square DataFrame with features as both index and columns
        threshold (float): minimum |correlation| to flag as an alert
    Returns:
        list: List of dictionaries containing feature pairs and their correlation values, \
         where the absolute correlation is greater than or equal to the threshold.
    """
    features = list(corr_df.columns)
    alerts = []

    for i, f1 in enumerate(features):
        for f2 in features[i + 1:]:
            value = corr_df.loc[f1, f2]
            if pd.notna(value) and abs(value) >= threshold:
                alerts.append({
                    "feature_1": f1,
                    "feature_2": f2,
                    "correlation": round(float(value), 3),
                })

    alerts.sort(key=lambda a: abs(a["correlation"]), reverse=True)
    return alerts
