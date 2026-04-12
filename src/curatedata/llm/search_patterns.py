"""
Module for searching patterns in datasets.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import HDBSCAN, DBSCAN, OPTICS
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import lightgbm as lgb
from itertools import product
from typeguard import typechecked
import matplotlib.pyplot as plt

from src.curatedata.utils.helpers import get_categorical_features, get_numeric_features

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

def _search_pattern_helper(pattern, dataset):
    mask = pd.Series(True, index=dataset.index)
    eps = 1e-6

    for feature_name, feature_values in pattern["features"].items():
        if feature_values is None:
            mask &= dataset[feature_name].isna()
        elif isinstance(feature_values, list):
            mask = mask & dataset[feature_name].isin(feature_values)
        elif isinstance(feature_values, dict) \
            and "min" in feature_values and "max" in feature_values:
            mask = mask & (
                    (dataset[feature_name] >= feature_values["min"] - eps) &
                    (dataset[feature_name] <= feature_values["max"] + eps)
                )
        else:
            mask = mask & (dataset[feature_name] == feature_values)
        mask &= mask.fillna(False)

    return mask

def _extract_rules_lgbm(clf, dataset: pd.DataFrame, categorical_features: list) -> list:
    tree_df = clf.booster_.trees_to_dataframe()
    total = len(dataset)

    def _parse_threshold(threshold, is_categorical):
        print(f"Parsing threshold: {threshold} (categorical={is_categorical})")
        if is_categorical:
            # LightGBM encodes categorical splits as "||val1||val2||"
            vals = [v for v in str(threshold).split("||") if v.strip() != ""]
            return [int(v) for v in vals]
        return round(float(threshold), 3)

    def recurse(node_index: str, bounds: dict) -> list:
        row = tree_df[tree_df["node_index"] == node_index]
        if row.empty:
            return []

        row = row.iloc[0]

        # If it's a split node
        if pd.isna(row["split_feature"]):
            if row["value"] > 0:
                return []

            # Each feature with includes_nan=True spawns two variants: range and null
            feature_options = {}
            for feat, cond in bounds.items():
                if cond is None:
                    feature_options[feat] = [None]
                elif isinstance(cond, dict) and "categories" in cond:
                    opts = [cond["categories"]]
                    if cond.get("includes_nan", False):
                        opts.append(None)
                    feature_options[feat] = opts
                elif isinstance(cond, dict) and "min" in cond:
                    opts = [{"min": cond["min"], "max": cond["max"]}]
                    if cond.get("includes_nan", False):
                        opts.append(None)
                    feature_options[feat] = opts
                else:
                    feature_options[feat] = [cond]

            feat_keys = list(feature_options.keys())
            rules = []

            for combo in product(*[feature_options[k] for k in feat_keys]):
                features_out = dict(zip(feat_keys, combo))
                pattern = {
                    "features": features_out,
                    "description": "",
                    "count": 0,
                    "percentage": 0,
                    "occurrence": ""
                }
                mask = _search_pattern_helper(pattern, dataset)
                count = int(mask.sum())

                if count == 0:
                    continue

                rules.append({
                    "features": features_out,
                    "description": "",
                    "count": int(count),
                    "percentage": round(count/total*100, 2),
                    "occurrence": ""
                })

            return rules

        feature = row["split_feature"]
        is_categorical = feature in categorical_features
        missing_dir = row["missing_direction"]
        threshold_parsed = _parse_threshold(row["threshold"], is_categorical)

        current = bounds.get(feature)

        if is_categorical:
            # Left branch: categories in the split set
            left_bounds = dict(bounds)
            left_bounds[feature] = {
                "categories": threshold_parsed,
                "includes_nan": missing_dir == "left"
            }

            # Right branch: categories NOT in the split set
            # Get all known categories from the dataset
            all_cats = dataset[feature].dropna().unique().tolist()
            right_cats = [c for c in all_cats if c not in threshold_parsed]
            right_bounds = dict(bounds)
            right_bounds[feature] = {
                "categories": right_cats,
                "includes_nan": missing_dir == "right"
            }
        else:
            if isinstance(current, dict) and "min" in current:
                current_min = current["min"]
                current_max = current["max"]
            else:
                current_min = round(float(dataset[feature].min()), 3)
                current_max = round(float(dataset[feature].max()), 3)

            left_bounds = dict(bounds)
            left_bounds[feature] = {
                "min": current_min,
                "max": threshold_parsed,
                "includes_nan": missing_dir == "left"
            }

            right_bounds = dict(bounds)
            right_bounds[feature] = {
                "min": threshold_parsed,
                "max": current_max,
                "includes_nan": missing_dir == "right"
            }

        return recurse(row["left_child"], left_bounds) + recurse(row["right_child"], right_bounds)

    root = tree_df[tree_df["node_depth"] == 1].iloc[0]["node_index"]
    return recurse(root, {})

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
            detection_method = None

    # --- Build mask for known pattern ---
    mask = pd.Series(True, index=dataset.index)
    mask = _search_pattern_helper(pattern, dataset)

    features = pattern["features"].keys()

    df_pattern = dataset[features].copy()

    not_detected_mask = ~mask
    df_not_detected = df_pattern[not_detected_mask]

    if len(df_not_detected) == 0:
        print(f"Pattern '{pattern['description']}' detected in all samples.")
        return []

    continuous_features = get_numeric_features(df_not_detected)
    categorical_features = get_categorical_features(df_not_detected)

    if mode == "cluster":
        preprocessed_not_detected, _, _, _ = _preprocess_features(
            df_not_detected, continuous_features, categorical_features
        )

        raw_labels = detection_method.fit_predict(preprocessed_not_detected)
        unique_cluster_ids = sorted({l + 1 for l in raw_labels if l != -1})

        if not unique_cluster_ids:
            print("Only noise detected.")
    elif mode == "tree":
        print(mask)
        df_pattern = df_pattern.copy()
        df_pattern["target"] = mask.astype(int)

        clf = lgb.LGBMClassifier(
            max_depth=3,
            n_estimators=1,
            min_child_samples=5,
            class_weight="balanced"
        )
        clf.fit(
            df_pattern[list(features)],
            df_pattern["target"],
            categorical_feature=categorical_features
        )

        rules = _extract_rules_lgbm(clf, df_pattern, categorical_features)
        if len(rules) == 1 and rules[0]["features"] == {}:
            print("No patterns detected by the decision tree.")
            return []
        return rules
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

        mask = _search_pattern_helper(pattern, dataset)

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
