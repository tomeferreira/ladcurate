"""
Module for searching patterns in datasets.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import HDBSCAN, DBSCAN, OPTICS
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from typeguard import typechecked

from src.curatedata.utils.helpers import get_categorical_features, get_numeric_features
from src.curatedata.llm.helpers import search_pattern_helper
from src.curatedata.utils.preprocessing import normalize, one_hot_encode

NOISE_CLUSTERERS = (HDBSCAN, DBSCAN, OPTICS)

####################
# Helper Functions #
####################

def _preprocess_features(
    df: pd.DataFrame,
    continuous_features: list,
    categorical_features: list
) -> tuple[np.ndarray, StandardScaler | None, OneHotEncoder | None, list]:
    scaler = None
    encoder = None
    ohe_columns = []

    if continuous_features:
        df, scaler = normalize(df, continuous_features)

    if categorical_features:
        df, ohe_columns, encoder = one_hot_encode(df, categorical_features)

    return df, scaler, encoder, ohe_columns

def _format_cluster_rules(
    n_samples: int,
    df_not_detected: pd.DataFrame,
    raw_labels: np.ndarray,
    continuous_features: list,
    categorical_features: list,
    unique_cluster_ids: list
):
    patterns = []
    for cid in unique_cluster_ids:
        cluster_mask = raw_labels == (cid - 1)
        pattern = {
            "features": {},
            "description": "",
            "count": int(cluster_mask.sum()),
            "percentage": round(cluster_mask.sum()/n_samples*100,2),
            "occurrence": "",
            "matching_rows": df_not_detected[cluster_mask].head(5).to_dict(orient="records")
        }
        cluster_data = df_not_detected[continuous_features + categorical_features][cluster_mask]
        for feat in continuous_features:
            pattern["features"][feat] = {
                "min": float(round(cluster_data[feat].min(), 3)),
                "max": float(round(cluster_data[feat].max(), 3))
            }
        for feat in categorical_features:
            vals = cluster_data[feat].unique().tolist()
            pattern["features"][feat] = vals[0] if len(vals) == 1 else vals
        patterns.append(pattern)

    return patterns

####################
# Public Functions #
####################

@typechecked
def get_not_detected_patterns(
    pattern: dict,
    dataset: pd.DataFrame,
    mode = "cluster",
    detection_method = None,
    columns: dict | None = None
) -> list:
    if detection_method is None:
        if mode == "cluster":
            detection_method = HDBSCAN()
        else:
            detection_method = None

    # --- Build mask for known pattern ---
    mask = pd.Series(True, index=dataset.index)
    mask = search_pattern_helper(pattern, dataset)

    features = pattern["features"].keys()

    df_pattern = dataset[features].copy()

    not_detected_mask = ~mask
    df_not_detected = df_pattern[not_detected_mask]

    if len(df_not_detected) == 0:
        print(f"Pattern '{pattern['description']}' detected in all samples.")
        return []

    continuous_features = get_numeric_features(df_not_detected, dtype=columns)
    categorical_features = get_categorical_features(df_not_detected, dtype=columns)

    if mode == "cluster":
        preprocessed_not_detected, _, _, _ = _preprocess_features(
            df_not_detected, continuous_features, categorical_features
        )

        raw_labels = detection_method.fit_predict(preprocessed_not_detected)
        unique_cluster_ids = sorted({l + 1 for l in raw_labels if l != -1})

        if not unique_cluster_ids:
            print("Only noise detected.")
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return _format_cluster_rules(
                dataset.shape[0],
                df_not_detected, raw_labels,
                continuous_features, categorical_features,
                unique_cluster_ids
            )

@typechecked
def search_patterns_in_dataset(patterns: list, dataset: pd.DataFrame):
    """
    Search for patterns in the dataset and return a dictionary with pattern information, including:
        - count: number of occurrences of the pattern
        - percentage: percentage of occurrences of the pattern
        - features: the features of the pattern
        - matching_rows: a sample of the rows that match the pattern
    """

    pattern_info = list()

    for pattern in patterns:
        mask = pd.Series(True, index=dataset.index)

        mask = search_pattern_helper(pattern, dataset)

        count = mask.sum()

        df_occurrence = dataset[mask]

        pattern_info.append(
            {
                "description": pattern["description"],
                "occurrence": pattern["occurrence"],
                "count": int(count),
                "percentage": count/len(dataset)*100,
                "features": pattern["features"],
                "matching_rows": df_occurrence.head(5).to_dict(orient="records")
            }
        )

    return pattern_info

if __name__ == "__main__":
    import json
    with open(
        "src\\curatedata\\logs\\run_2026-03-31_16-23-19\\patterns\\pattern_report.json",
        "r",
        encoding="utf-8"
    ) as f:
        patterns = json.load(f)
    patterns = patterns["response"]["patterns"]
    dataset = pd.read_csv("datasets_test\\bccoimbra_missing.csv")
    clustering_methods = [DBSCAN(), HDBSCAN(), OPTICS()]
    for clusterer in clustering_methods:
        print(f"Using clusterer: {clusterer.__class__.__name__}")
        for pattern in patterns:
            print(f"Pattern: {pattern['description']}")
            print(get_not_detected_patterns(pattern, dataset, mode="tree"))
        wait = input("Press Enter to continue to the next clusterer...")
