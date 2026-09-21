import os
import yaml
import pandas as pd
from typeguard import typechecked

@typechecked
def load_config() -> dict:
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
    categorical = set(get_categorical_features(df, max_unique=max_unique, dtype=dtype))
    numeric = df.select_dtypes(include=["number"]).columns
    return [col for col in numeric if col not in categorical]

def sort_patterns_by_occurrence(context_checking_results):
    occurrence_order = {"FREQUENT": 0, "INFREQUENT": 1}

    return sorted(
        context_checking_results,
        key=lambda item: occurrence_order[item["occurrence"]]
    )

def get_correlation_alerts(corr_df: pd.DataFrame, threshold: float = 0.5) -> list:
    """
    Extract high-correlation alerts from a correlation matrix (DataFrame).

    Args:
        corr_df: square DataFrame with features as both index and columns
        threshold: minimum |correlation| to flag as an alert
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
