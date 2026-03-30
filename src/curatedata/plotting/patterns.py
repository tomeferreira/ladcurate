import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from numbers import Number
from typeguard import typechecked

####################
# Helper Functions #
####################

@typechecked
def _add_bounding_box_trace_2d(
    fig: go.Figure,
    x0: Number, x1: Number,
    y0: Number, y1: Number,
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

@typechecked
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

@typechecked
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
) -> pd.Series:
    unified = pd.Series(index=dataset.index, dtype=object)
    unified[detected_mask] = "Detected Pattern"
    labels = ["Noise" if l == -1 else f"Undetected Pattern {l + 1}" for l in raw_labels]
    unified.loc[not_detected_mask] = pd.Series(labels, index=dataset.index[not_detected_mask])
    return unified

def _get_detected_bbox(
    pattern: dict,
    dataset: pd.DataFrame,
    detected_mask: pd.Series
) -> dict:
    bbox = {}
    for feat, feature_values in pattern["features"].items():
        if isinstance(feature_values, dict) and "min" in feature_values and "max" in feature_values:
            bbox[feat] = (feature_values["min"], feature_values["max"])
        else:
            col = dataset.loc[detected_mask, feat]
            print(f"{col} does not have explicit min/max, computing from detected data.")
            bbox[feat] = (col.min(), col.max()) if not col.empty else (None, None)
    return bbox

def _build_color_discrete_map(unique_cluster_ids: list, color_map: dict) -> dict:
    return {
        **{f"Cluster {cid}": color_map[cid] for cid in unique_cluster_ids},
        "Detected Pattern": color_map["detected"],
        "Noise": color_map["noise"],
    }

def _apply_legendgroups(fig: go.Figure):
    for trace in fig.data:
        trace.legendgroup = trace.name

####################
# Public Functions #
####################

def plot_not_detected_clusters(
    df: pd.DataFrame,
    df_not_detected: pd.DataFrame,
    df_preprocessed: np.ndarray,
    pattern: dict,
    raw_labels: np.ndarray,
    unique_cluster_ids: list,
    detected_mask: pd.Series,
    reduction: str = "tsne",
) -> go.Figure:
    not_detected_mask = ~detected_mask
    features = df.columns.tolist()
    title = pattern["description"]

    color_map = _get_color_map(unique_cluster_ids)
    unified_labels = _build_unified_labels(df, detected_mask, not_detected_mask, raw_labels)
    color_discrete_map = _build_color_discrete_map(unique_cluster_ids, color_map)

    plot_data = df.copy()
    plot_data["Cluster"] = unified_labels.values

    if len(features) == 1:
        fig = px.histogram(
            plot_data, x=features[0],
            color="Cluster",
            color_discrete_map=color_discrete_map,
            title=title,
        )
        for cid in unique_cluster_ids:
            cluster_data = df_not_detected[raw_labels == (cid - 1)]
            fig.add_vrect(
                x0=cluster_data[features[0]].min(),
                x1=cluster_data[features[0]].max(),
                fillcolor=color_map[cid], opacity=0.2,
                layer="below", line_width=1,
                annotation_text=f"Cluster {cid}",
                annotation_position="top left",
            )

    elif len(features) == 2:
        fig = px.scatter(
            plot_data, x=features[0], y=features[1],
            color="Cluster",
            color_discrete_map=color_discrete_map,
            title=title,
        )
        _apply_legendgroups(fig)

        for cid in unique_cluster_ids:
            cluster_data = df_not_detected[raw_labels == (cid - 1)]
            print(cluster_data[features[0]].min())
            _add_bounding_box_trace_2d(
                fig,
                x0=cluster_data[features[0]].min(), x1=cluster_data[features[0]].max(),
                y0=cluster_data[features[1]].min(), y1=cluster_data[features[1]].max(),
                color=color_map[cid], name=f"Cluster {cid}",
            )

        detected_bbox = _get_detected_bbox(pattern, df, detected_mask)
        _add_bounding_box_trace_2d(
            fig,
            x0=detected_bbox[features[0]][0], x1=detected_bbox[features[0]][1],
            y0=detected_bbox[features[1]][0], y1=detected_bbox[features[1]][1],
            color=color_map["detected"], name="Detected Pattern", dash="dash",
        )

    else:
        if reduction == "tsne":
            reducer = TSNE(n_components=2, random_state=42)
        else:
             reducer = PCA(n_components=2)
        coords = reducer.fit_transform(df_preprocessed)
        reduced = pd.DataFrame(coords, columns=["Dimension 1", "Dimension 2"], index=df.index)
        reduced["Cluster"] = unified_labels.values
        fig = px.scatter(
            reduced, x="Dimension 1", y="Dimension 2",
            color="Cluster",
            color_discrete_map=color_discrete_map,
            title=f"{title} ({reduction.upper()} — hulls illustrative only)",
        )
        _apply_legendgroups(fig)

        for cid in unique_cluster_ids:
            pts = coords[not_detected_mask][raw_labels == (cid - 1)]
            _add_convex_hull_trace(fig, pts, color=color_map[cid], name=f"Cluster {cid}")

        detected_pts = coords[detected_mask.values]
        _add_convex_hull_trace(
            fig,
            detected_pts,
            color=color_map["detected"],
            name="Detected Pattern"
        )

    return fig

def plot_pattern_ranges(patterns: list[dict], labels: list[str] | None = None) -> go.Figure:
    colors = px.colors.qualitative.Plotly

    continuous_rows = []
    categorical_rows = []

    for i, pattern in enumerate(patterns):
        label = labels[i] if labels and i < len(labels) else f"Pattern {i + 1}"
        for feature, value in pattern["features"].items():
            if isinstance(value, dict) and "min" in value and "max" in value:
                continuous_rows.append({
                    "pattern": label,
                    "feature": feature,
                    "min": value["min"],
                    "max": value["max"],
                    "color": colors[i % len(colors)],
                })
            else:
                vals = value if isinstance(value, list) else [value]
                categorical_rows.append({
                    "pattern": label,
                    "feature": feature,
                    "values": ", ".join(map(str, vals)),
                    "color": colors[i % len(colors)],
                })

    has_categoricals = bool(categorical_rows)
    features = list(dict.fromkeys(r["feature"] for r in continuous_rows))

    fig = make_subplots(
        rows=2 if has_categoricals else 1,
        cols=1,
        row_heights=[0.7, 0.3] if has_categoricals else [1.0],
        vertical_spacing=0.05,
        subplot_titles=["Continuous ranges", "Categorical values"] if has_categoricals else None,
    )

    # --- continuous bars ---
    for i, pattern in enumerate(patterns):
        if labels and i < len(labels):
            label = labels[i]
        else:
            label = f"Pattern {i + 1}"
        row_map = {
            r["feature"]: r
            for r in continuous_rows if r["pattern"] == label
        }
        for j, feature in enumerate(features):
            if feature not in row_map:
                continue
            r = row_map[feature]
            fig.add_trace(go.Bar(
                name=label,
                x=[r["max"] - r["min"]],
                y=[feature],
                base=[r["min"]],
                orientation="h",
                marker_color=r["color"],
                opacity=0.75,
                legendgroup=label,
                showlegend=(j == 0),
                customdata=[[label, r["min"], r["max"], pattern["occurrence"]]],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "%{y}: [%{customdata[1]}, %{customdata[2]}]<br>"
                    "%{customdata[3]}<extra></extra>"
                ),
            ), row=1, col=1)

    # --- categorical scatter ---
    if has_categoricals:
        cat_features = list(dict.fromkeys(r["feature"] for r in categorical_rows))

        all_values = {}
        for r in categorical_rows:
            all_values.setdefault(r["feature"], set()).update(r["values"].split(", "))

        for i, pattern in enumerate(patterns):
            if labels and i < len(labels):
                label = labels[i]
            else:
                label = f"Pattern {i + 1}"
            pattern_rows = {
                r["feature"]: r["values"].split(", ") for r in categorical_rows if r["pattern"] == label
            }

            for feature in cat_features:
                active_vals = pattern_rows.get(feature, [])

                if active_vals:
                    fig.add_trace(go.Scatter(
                        name=label,
                        x=active_vals,
                        y=[feature] * len(active_vals),
                        mode="markers",
                        marker=dict(color=colors[i % len(colors)], size=14, opacity=0.85,
                                    line=dict(color="white", width=1.5)),
                        legendgroup=label,
                        showlegend=False,
                        hovertemplate=f"<b>{label}</b><br>{feature}: %{{x}}<extra></extra>",
                    ), row=2, col=1)

        fig.update_xaxes(showgrid=True, gridcolor="lightgrey", row=2, col=1)
        fig.update_yaxes(
            categoryorder="array",
            categoryarray=cat_features[::-1],
            row=2, col=1,
        )

    fig.update_layout(
        barmode="overlay",
        legend_title="Pattern",
        height=max(
            400,
            len(features) * 60 + (len(set(r["feature"] for r in categorical_rows)
            ) * 60 if has_categoricals \
            else 0) + 100),
        margin=dict(l=120, r=20, t=40, b=40),
    )

    return fig
