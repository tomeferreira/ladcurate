"""
Module for pattern-related visualisations.
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typeguard import typechecked

@typechecked
def plot_pattern_ranges(patterns: list[dict], labels: list[str] | None = None) -> go.Figure:
    """
    Plots the ranges of continuous features and the values of categorical features 
    for a list of patterns.

    Args:
        patterns (list[dict]): A list of patterns, where each pattern is a dictionary \
            containing feature ranges and values.
        labels (list[str] | None): Optional list of labels for the patterns. If not provided, \
            default labels will be used.
    Returns:
        go.Figure: A Plotly figure object containing the visualisation of the patterns.
    """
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
                r["feature"]: r["values"].split(", ") \
                    for r in categorical_rows if r["pattern"] == label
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
