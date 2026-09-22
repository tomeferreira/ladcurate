"""
Module for searching patterns in datasets.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import HDBSCAN, DBSCAN, OPTICS
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from typeguard import typechecked

from src.curatedata.utils.helpers import get_categorical_features, get_numeric_features
from src.curatedata.llm.helpers import search_pattern_helper
from src.curatedata.utils.preprocessing import normalize, one_hot_encode

NOISE_CLUSTERERS = (HDBSCAN, DBSCAN, OPTICS)

####################
# Helper Functions #
####################

@typechecked
def _preprocess_features(
    df: pd.DataFrame,
    continuous_features: list,
    categorical_features: list
) -> tuple[pd.DataFrame, MinMaxScaler | None, OneHotEncoder | None, list]:
    """
    Preprocesses the features in the dataframe by normalizing continuous features 
    and one-hot encoding categorical features.
    """
    scaler = None
    encoder = None
    ohe_columns = []

    if continuous_features:
        df, scaler = normalize(df, continuous_features)

    if categorical_features:
        df, ohe_columns, encoder = one_hot_encode(df, categorical_features)

    return df, scaler, encoder, ohe_columns

@typechecked
def _format_cluster_rules(
    n_samples: int,
    df_not_detected: pd.DataFrame,
    raw_labels: np.ndarray,
    continuous_features: list,
    categorical_features: list,
    unique_cluster_ids: list
):
    """
    Formats the cluster rules into a list of dictionaries containing 
    information about each cluster, including:
        - features: the features of the cluster
        - count: the number of samples in the cluster
        - percentage: the percentage of samples in the cluster
        - matching_rows: a sample of the rows that match the cluster
    """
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
    """
    Find patterns in the dataset that are not detected by the given pattern.
    To do this it uses a clustering algorithm to find clusters of data points \
    that do not match the given pattern.

    Args:
        pattern (dict): The pattern to search for in the dataset.
        dataset (pd.DataFrame): The dataset to search for patterns in.
        mode (str): The mode of operation. Currently only "cluster" is supported.
        detection_method: The clustering algorithm to use. If None, HDBSCAN is used by default.
        columns (dict | None): A dictionary specifying the data types \
                               of the columns in the dataset.
    Returns:
        list: A list of patterns that are not detected by the given pattern.
    """
    if detection_method is None:
        if mode == "cluster":
            detection_method = HDBSCAN()
        else:
            detection_method = None

    # --- Build mask for known pattern ---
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
def search_patterns_in_dataset(patterns: list, dataset: pd.DataFrame) -> list:
    """
    Search for patterns in the dataset and return a dictionary with pattern information, including:
        - count: number of occurrences of the pattern
        - percentage: percentage of occurrences of the pattern
        - features: the features of the pattern
        - matching_rows: a sample of the rows that match the pattern
    
    Args:
        patterns (list): A list of patterns to search for in the dataset.
        dataset (pd.DataFrame): The dataset to search for patterns in.
    Returns:
        list: A list of dictionaries containing pattern information.
    """

    pattern_info = list()

    for pattern in patterns:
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
