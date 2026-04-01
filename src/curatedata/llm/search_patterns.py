"""
Module for searching patterns in datasets.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.cluster import HDBSCAN, DBSCAN, OPTICS
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, _tree
from typeguard import typechecked

from src.curatedata.utils.helpers import get_categorical_features, get_numeric_features
from src.curatedata.plotting.patterns import plot_not_detected_clusters

NOISE_CLUSTERERS = (HDBSCAN, DBSCAN, OPTICS)

####################
# Helper Functions #
####################

def _preprocess_features(
    df: pd.DataFrame,
    continuous_features: list,
    categorical_features: list
) -> tuple[np.ndarray, StandardScaler | None, OneHotEncoder | None, list]:
    parts = []
    scaler = None
    encoder = None
    ohe_columns = []

    if continuous_features:
        scaler = StandardScaler()
        parts.append(scaler.fit_transform(df[continuous_features]))

    if categorical_features:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        ohe_array = encoder.fit_transform(df[categorical_features])
        parts.append(ohe_array)
        ohe_columns = encoder.get_feature_names_out(categorical_features).tolist()

    x = np.hstack(parts) if parts else np.empty((len(df), 0))
    return x, scaler, encoder, ohe_columns

def _format_cluster_rules(
    df_not_detected: pd.DataFrame,
    raw_labels: np.ndarray,
    continuous_features: list,
    categorical_features: list,
    unique_cluster_ids: list
):
    patterns = []
    for cid in unique_cluster_ids:
        cluster_mask = raw_labels == (cid - 1)
        pattern = {"features": {}, "description": "", "occurrence": f"{cluster_mask.sum()} samples"}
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

def _search_pattern_helper(pattern, dataset):
    mask = pd.Series(True, index=dataset.index)
    eps = 1e-6

    for feature_name, feature_values in pattern["features"].items():
        if isinstance(feature_values, list):
            mask = mask & dataset[feature_name].isin(feature_values)
        elif isinstance(feature_values, dict) \
            and "min" in feature_values and "max" in feature_values:
            mask = mask & (
                    (dataset[feature_name] >= feature_values["min"] - eps) &
                    (dataset[feature_name] <= feature_values["max"] + eps)
                )
        else:
            mask = mask & (dataset[feature_name] == feature_values)

    return mask

def __clean_val(val):
    if hasattr(val, 'item'):
        val = val.item()
    return round(val, 3)

def _extract_rules(tree, dataset, feature_names):
    """
    Does not work propelly yet
    """
    tree_ = tree.tree_
    rules = []

    def recurse(node, bounds):
        # If leaf node
        if tree_.feature[node] == _tree.TREE_UNDEFINED:
            # Get the majority class
            class_id = tree_.value[node][0].argmax()
            if class_id == 0:
                rules.append({"features": dict(bounds)})
            return

        feature = feature_names[tree_.feature[node]]
        threshold = tree_.threshold[node]

        # Go left (<= threshold)
        left_bounds = dict(bounds)
        left_bounds[feature] = {
            "min": __clean_val(bounds.get(feature, {}).get("min", dataset[feature].min())),
            "max": __clean_val(threshold)
        }
        recurse(tree_.children_left[node], left_bounds)

        # Go right (> threshold)
        right_bounds = dict(bounds)
        right_bounds[feature] = {
            "min": __clean_val(threshold),
            "max": __clean_val(bounds.get(feature, {}).get("max", dataset[feature].max()))
        }
        recurse(tree_.children_right[node], right_bounds)

    recurse(0, {})
    return rules

####################
# Public Functions #
####################

@typechecked
def get_not_detected_patterns(
    pattern: dict,
    dataset: pd.DataFrame,
    mode = "cluster",
    detection_method = None,
) -> list:
    if detection_method is None:
        if mode == "cluster":
            detection_method = HDBSCAN()
        else:
            detection_method = DecisionTreeClassifier(max_depth=3)

    # --- Build mask for known pattern ---
    mask = pd.Series(True, index=dataset.index)
    mask = _search_pattern_helper(pattern, dataset)

    features = pattern["features"].keys()

    df_pattern = dataset[features]

    not_detected_mask = ~mask
    df_not_detected = df_pattern[not_detected_mask]

    if len(df_not_detected) == 0:
        print(f"Pattern '{pattern['description']}' detected in all samples.")
        return None, []

    if mode == "cluster":
        continuous_features = get_numeric_features(df_not_detected)
        categorical_features = get_categorical_features(df_not_detected)
        preprocessed_not_detected, _, _, _ = _preprocess_features(
            df_not_detected, continuous_features, categorical_features
        )

        raw_labels = detection_method.fit_predict(preprocessed_not_detected)
        unique_cluster_ids = sorted({l + 1 for l in raw_labels if l != -1})

        if not unique_cluster_ids:
            print("Only noise detected.")
    elif mode == "tree":
        df_pattern["target"] = mask.astype(int)
        detection_method.fit(df_pattern[features], df_pattern["target"])
        rules = _extract_rules(detection_method, df_pattern[features], list(features))
        print(rules)
        return None, []
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return _format_cluster_rules(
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

    pattern_info = dict()

    for pattern in patterns:
        mask = pd.Series(True, index=dataset.index)

        mask = _search_pattern_helper(pattern, dataset)

        count = mask.sum()

        df_occurrence = dataset[mask]

        pattern_info[pattern["description"]] = {
            "occurrence": pattern["occurrence"],
            "count": count,
            "percentage": count/len(dataset)*100,
            "features": pattern["features"],
            "matching_rows": df_occurrence.head().to_dict(orient="records")
        }

    return pattern_info

if __name__ == "__main__":
    import json
    with open("src\\curatedata\\logs\\run_2026-03-31_16-23-19\\patterns\\pattern_report.json", "r", encoding="utf-8") as f:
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
