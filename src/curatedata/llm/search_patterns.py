"""
Module for searching patterns in datasets.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import HDBSCAN, DBSCAN, OPTICS
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from scipy.spatial import ConvexHull
from typeguard import typechecked

from src.curatedata.profiling.statistics import get_categorical_features, get_numeric_features

NOISE_CLUSTERERS = (HDBSCAN, DBSCAN, OPTICS)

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


def _get_color_map(
    unique_cluster_ids: list,
    detected_color: str = "red",
    noise_color: str = "lightgrey"
) -> dict:
    colors = px.colors.qualitative.Plotly
    return {
        **{cid: colors[i % len(colors)] for i, cid in enumerate(unique_cluster_ids)},
        "detected": detected_color,
        "noise": noise_color,
    }


def _build_unified_labels(
    dataset: pd.DataFrame,
    detected_mask: pd.Series,
    not_detected_mask: pd.Series,
    raw_labels: np.ndarray,
    has_noise: bool
) -> pd.Series:
    unified = pd.Series(index=dataset.index, dtype=object)
    unified[detected_mask] = "Detected Pattern"
    if has_noise:
        unified.loc[not_detected_mask] = pd.Series(
            ["Noise" if l == -1 else f"Cluster {l + 1}" for l in raw_labels],
            index=dataset.index[not_detected_mask]
        )
    else:
        unified[not_detected_mask] = [f"Cluster {l + 1}" for l in raw_labels]
    return unified


def _format_cluster_rules(
    df_not_detected: pd.DataFrame,
    raw_labels: np.ndarray,
    continuous_features: list,
    categorical_features: list,
    unique_cluster_ids: list,
    title: str
):
    patterns = []
    print(f"\n=== {title} ===")
    for cid in unique_cluster_ids:
        cluster_mask = raw_labels == (cid - 1)
        pattern = {"features": {}, "description": "", "occurrence": f"{cluster_mask.sum()} samples"}
        cluster_data = df_not_detected[continuous_features + categorical_features][cluster_mask]
        for feat in continuous_features:
            pattern["features"][feat] = {"min": float(round(cluster_data[feat].min(), 3)), "max": float(round(cluster_data[feat].max(), 3))}
        for feat in categorical_features:
            vals = cluster_data[feat].unique().tolist()
            pattern["features"][feat] = vals[0] if len(vals) == 1 else vals
        patterns.append(pattern)
    
    return patterns


def _add_bounding_box_trace_2d(
    fig: go.Figure,
    x0: float, x1: float,
    y0: float, y1: float,
    color: str,
    name: str,
    dash: str = "solid"
):
    fig.add_trace(go.Scatter(
        x=[x0, x1, x1, x0, x0],
        y=[y0, y0, y1, y1, y0],
        mode="lines",
        fill="toself",
        fillcolor=color,
        opacity=0.15,
        line=dict(color=color, width=2, dash=dash),
        name=name,
        legendgroup=name,
        showlegend=False,
        hoverinfo="skip"
    ))


def _add_convex_hull_trace(
    fig: go.Figure,
    pts: np.ndarray,
    color: str,
    name: str
):
    if len(pts) < 3:
        return
    try:
        hull = ConvexHull(pts)
        hull_pts = pts[hull.vertices]
        hull_pts = np.vstack([hull_pts, hull_pts[0]])
        fig.add_trace(go.Scatter(
            x=hull_pts[:, 0], y=hull_pts[:, 1],
            fill="toself",
            mode="lines",
            name=f"{name} region",
            opacity=0.15,
            line=dict(color=color),
            legendgroup=name,
            showlegend=False,
            hoverinfo="skip"
        ))
    except Exception as e:
        print(f"ConvexHull failed: {e}")

def _get_detected_bbox(
    pattern: dict,
    dataset: pd.DataFrame,
    detected_mask: pd.Series
) -> dict:
    bbox = {}
    for feat in dataset.columns:
        feature_values = pattern["features"].get(feat)
        if isinstance(feature_values, dict) and "min" in feature_values and "max" in feature_values:
            bbox[feat] = (feature_values["min"], feature_values["max"])
        else:
            detected_data = dataset.loc[detected_mask, feat]
            if detected_data.empty:
                bbox[feat] = (None, None)
            else:
                bbox[feat] = (detected_data.min(), detected_data.max())
    return bbox

@typechecked
def search_not_detected_patterns_in_dataset(
    patterns: list,
    dataset: pd.DataFrame,
    clusterer=None,
    reduction: str = "tsne",
    show_fig: bool = True
) -> dict:
    if clusterer is None:
        clusterer = HDBSCAN(min_cluster_size=10)

    has_noise = isinstance(clusterer, NOISE_CLUSTERERS)

    patterns_not_found = {"patterns": []}

    for pattern in patterns:
        # --- Build mask for known pattern ---
        mask = pd.Series(True, index=dataset.index)
        eps = 1e-6
        features = []
        for feature_name, feature_values in pattern["features"].items():
            features.append(feature_name)
            if isinstance(feature_values, list):
                mask = mask & dataset[feature_name].isin(feature_values)
            elif isinstance(feature_values, dict) and "min" in feature_values and "max" in feature_values:
                mask = mask & (
                        (dataset[feature_name] >= feature_values["min"] - eps) &
                        (dataset[feature_name] <= feature_values["max"] + eps)
                    )
            else:
                mask = mask & (dataset[feature_name] == feature_values)

        detected_mask = mask
        not_detected_mask = ~mask
        df_not_detected = dataset[not_detected_mask].reset_index(drop=True)

        if len(df_not_detected) == 0:
            print(f"Pattern '{pattern['description']}' detected in all samples.")
            continue

        # --- Identify feature types and preprocess ---
        continuous_features = get_numeric_features(df_not_detected[features])
        categorical_features = get_categorical_features(df_not_detected[features])
        X, _, _, _ = _preprocess_features(
            df_not_detected, continuous_features, categorical_features
        )

        # --- Cluster ---
        raw_labels = clusterer.fit_predict(X)
        unique_cluster_ids = sorted({l + 1 for l in raw_labels if l != -1})

        if not unique_cluster_ids:
            print("Only noise detected.")

        # --- Color map and unified labels ---
        color_map = _get_color_map(unique_cluster_ids)
        unified_labels = _build_unified_labels(
            dataset, detected_mask, not_detected_mask, raw_labels, has_noise
        )

        plot_data = dataset.copy()
        plot_data["Cluster"] = unified_labels.values

        color_discrete_map = {
            **{f"Cluster {cid}": color_map[cid] for cid in unique_cluster_ids},
            "Detected Pattern": color_map["detected"],
            "Noise": color_map["noise"]
        }

        title = pattern["description"]

        if show_fig:
            # --- Plot ---
            if len(features) == 1:
                # NOT TESTED
                # 1D continuous: histogram
                fig = px.histogram(
                    plot_data, x=features[0],
                    color="Cluster",
                    color_discrete_map=color_discrete_map,
                    title=title
                )
                for cid in unique_cluster_ids:
                    cluster_data = df_not_detected[features][raw_labels == (cid - 1)]
                    x0 = cluster_data[features[0]].min()
                    x1 = cluster_data[features[0]].max()
                    fig.add_vrect(
                        x0=x0,
                        x1=x1,
                        fillcolor=color_map[cid], opacity=0.2,
                        layer="below", line_width=1,
                        annotation_text=f"Cluster {cid}",
                        annotation_position="top left"
                    )

            elif len(features) == 2:
                # 2D continuous: scatter with toggleable bounding boxes
                fig = px.scatter(
                    plot_data, x=features[0], y=features[1],
                    color="Cluster",
                    color_discrete_map=color_discrete_map,
                    title=title
                )
                for trace in fig.data:
                    trace.legendgroup = trace.name

                for cid in unique_cluster_ids:
                    cluster_data = df_not_detected[features][raw_labels == (cid - 1)]
                    x0 = cluster_data[features[0]].min()
                    x1 = cluster_data[features[0]].max()
                    y0 = cluster_data[features[1]].min()
                    y1 = cluster_data[features[1]].max()
                    _add_bounding_box_trace_2d(
                        fig,
                        x0=x0, x1=x1,
                        y0=y0, y1=y1,
                        color=color_map[cid], name=f"Cluster {cid}"
                    )

                detected_bbox = _get_detected_bbox(pattern, dataset, detected_mask)
                _add_bounding_box_trace_2d(
                    fig,
                    x0=detected_bbox[features[0]][0], x1=detected_bbox[features[0]][1],
                    y0=detected_bbox[features[1]][0], y1=detected_bbox[features[1]][1],
                    color=color_map["detected"], name="Detected Pattern", dash="dash"
                )

            else:
                # 3+ features: dimensionality reduction
                if reduction == "tsne":
                    reducer = TSNE(n_components=2, random_state=42)
                else:
                    reducer = PCA(n_components=2)
                x_full, _, _, _ = _preprocess_features(
                        dataset[features], continuous_features, categorical_features
                    )
                coords = reducer.fit_transform(x_full)
                reduced = pd.DataFrame(coords, columns=["Dimension 1", "Dimension 2"], index=dataset.index)
                reduced["Cluster"] = unified_labels.values

                fig = px.scatter(
                    reduced, x="Dimension 1", y="Dimension 2",
                    color="Cluster",
                    color_discrete_map=color_discrete_map,
                    title=f"{title} ({reduction.upper()} — hulls illustrative only)"
                )
                for trace in fig.data:
                    trace.legendgroup = trace.name

                for cid in unique_cluster_ids:
                    coords_not_detected = coords[not_detected_mask]
                    pts = coords_not_detected[raw_labels == (cid - 1)]
                    _add_convex_hull_trace(fig, pts, color=color_map[cid], name=f"Cluster {cid}")

            fig.show()

        # --- Print rules in original feature space ---
        patterns_not_found["patterns"].extend(_format_cluster_rules(
                    df_not_detected, raw_labels,
                    continuous_features, categorical_features,
                    unique_cluster_ids, title
                )
        )
    return patterns_not_found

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

        for feature_name, feature_values in pattern["features"].items():

            if isinstance(feature_values, list):
                mask = mask & dataset[feature_name].isin(feature_values)
            elif isinstance(feature_values, dict) and \
                 "min" in feature_values and "max" in feature_values:
                min_val = feature_values["min"]
                max_val = feature_values["max"]

                mask = mask & (dataset[feature_name] >= min_val) & (dataset[feature_name] <= max_val)
            else:
                mask = mask & (dataset[feature_name] == feature_values)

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
    with open("src\\curatedata\\logs\\test_context_thoracic\\patterns\\pattern_report.json", "r", encoding="utf-8") as f:
        patterns = json.load(f)
    patterns = patterns["response"]["patterns"]
    dataset = pd.read_csv("datasets\\thoracic.csv")
    clustering_methods = [DBSCAN(), HDBSCAN(), OPTICS()]
    for clusterer in clustering_methods:
        print(f"Using clusterer: {clusterer.__class__.__name__}")
        pattern_info = search_not_detected_patterns_in_dataset(patterns, dataset, clusterer)
        print(pattern_info)
        wait = input("Press Enter to continue to the next clusterer...")
