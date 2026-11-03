"""
Module for pattern-related visualisations.
"""
from numbers import Number
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typeguard import typechecked

def _is_number(value) -> bool:
    return isinstance(value, Number) and not isinstance(value, bool)
 
 
@typechecked
def plot_pattern_ranges(patterns: list[dict], labels: list[str] | None = None) -> go.Figure:
    """
    Plots the ranges of continuous features and the values of categorical features
    for a list of patterns.
 
    Each categorical feature is drawn in its own row with its own x-axis, so features
    with different encodings (e.g. 0/1 and "A"/"B") never share an axis.
 
    Args:
        patterns (list[dict]): A list of patterns, where each pattern is a dictionary \
            containing feature ranges and values.
        labels (list[str] | None): Optional list of labels for the patterns. If not provided, \
            default labels will be used.
    Returns:
        go.Figure: A Plotly figure object containing the visualisation of the patterns.
    """
    colors = px.colors.qualitative.Plotly
    pattern_labels = [
        labels[i] if labels and i < len(labels) else f"Pattern {i + 1}"
        for i in range(len(patterns))
    ]
 
    continuous_rows = []
    categorical_rows = []
 
    for i, pattern in enumerate(patterns):
        for feature, value in pattern["features"].items():
            if isinstance(value, dict) and "min" in value and "max" in value:
                continuous_rows.append({
                    "pattern_idx": i,
                    "feature": feature,
                    "min": value["min"],
                    "max": value["max"],
                })
            else:
                vals = list(value) if isinstance(value, (list, tuple, set)) else [value]
                categorical_rows.append({
                    "pattern_idx": i,
                    "feature": feature,
                    "values": vals,
                })
 
    features = list(dict.fromkeys(r["feature"] for r in continuous_rows))
    cat_features = list(dict.fromkeys(r["feature"] for r in categorical_rows))
 
    # The categories of each feature, in display order: sorted when the feature is
    # numerically encoded (0, 1, 2, ...), otherwise in order of first appearance.
    cat_categories: dict[str, list[str]] = {}
    for feature in cat_features:
        raw = [v for r in categorical_rows if r["feature"] == feature for v in r["values"]]
        if all(_is_number(v) for v in raw):
            raw = sorted(raw)
        cat_categories[feature] = list(dict.fromkeys(str(v) for v in raw))
 
    # --- layout: one row for continuous ranges, then one row per categorical feature ---
    has_continuous = bool(features) or not cat_features
    cont_row = 1 if has_continuous else None
    first_cat_row = 2 if has_continuous else 1
    n_rows = int(has_continuous) + len(cat_features)
 
    continuous_px = max(len(features), 1) * 60
    # Each pattern gets its own lane within a categorical row, so patterns that share
    # a value don't hide each other's markers.
    lane_px = 22
    categorical_px = max(44, round(lane_px * (len(patterns) + 0.5)))
    gap_px = 50          # room between rows for x tick labels and titles
    row_px = ([continuous_px] if has_continuous else []) + [categorical_px] * len(cat_features)
    plot_px = sum(row_px) + gap_px * (n_rows - 1)
 
    subplot_titles = None
    if cat_features:
        subplot_titles = (
            (["Continuous ranges"] if has_continuous else [])
            + ["Categorical values"]
            + [""] * (len(cat_features) - 1)
        )
 
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        row_heights=row_px,
        vertical_spacing=gap_px / plot_px if n_rows > 1 else 0.0,
        subplot_titles=subplot_titles,
    )
 
    # Each pattern gets exactly one legend entry, from whichever trace is drawn first.
    in_legend: set[int] = set()
 
    def show_in_legend(i: int) -> bool:
        if i in in_legend:
            return False
        in_legend.add(i)
        return True
 
    # --- continuous bars ---
    if has_continuous:
        for i, pattern in enumerate(patterns):
            label = pattern_labels[i]
            color = colors[i % len(colors)]
            row_map = {r["feature"]: r for r in continuous_rows if r["pattern_idx"] == i}
            for feature in features:
                if feature not in row_map:
                    continue
                r = row_map[feature]
                fig.add_trace(go.Bar(
                    name=label,
                    x=[r["max"] - r["min"]],
                    y=[feature],
                    base=[r["min"]],
                    orientation="h",
                    marker_color=color,
                    opacity=0.75,
                    legendgroup=f"pattern-{i}",
                    showlegend=show_in_legend(i),
                    customdata=[[label, r["min"], r["max"], pattern["occurrence"]]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "%{y}: [%{customdata[1]}, %{customdata[2]}]<br>"
                        "%{customdata[3]}<extra></extra>"
                    ),
                ), row=cont_row, col=1)
         # Feature names are labels, never numbers, even if they look numeric (e.g. "2020").
        fig.update_yaxes(type="category", row=cont_row, col=1)
 
    # --- categorical scatter: one row and one x-axis per feature ---
    for k, feature in enumerate(cat_features):
        row = first_cat_row + k
 
        for i in range(len(patterns)):
            label = pattern_labels[i]
            active_vals = [
                str(v)
                for r in categorical_rows
                if r["pattern_idx"] == i and r["feature"] == feature
                for v in r["values"]
            ]
            if not active_vals:
                continue
            fig.add_trace(go.Scatter(
                name=label,
                x=active_vals,
                y=[i] * len(active_vals),
                mode="markers",
                marker=dict(color=colors[i % len(colors)], size=14, opacity=0.85,
                            line=dict(color="white", width=1.5)),
                legendgroup=f"pattern-{i}",
                showlegend=show_in_legend(i),
                hovertemplate=f"<b>{label}</b><br>{feature}: %{{x}}<extra></extra>",
            ), row=row, col=1)
 
        fig.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=cat_categories[feature],
            showgrid=True,
            gridcolor="lightgrey",
            row=row, col=1,
        )
        # Lanes 0..n-1 top to bottom, labelled once with the feature name in the middle.
        fig.update_yaxes(
            type="linear",
            range=[len(patterns) - 0.25, -0.75],
            tickvals=[(len(patterns) - 1) / 2],
            ticktext=[feature],
            showgrid=False,
            zeroline=False,
            row=row, col=1,
        )
 
    fig.update_layout(
        barmode="overlay",
        legend_title="Pattern",
        height=max(400, plot_px + 100),
        margin=dict(l=120, r=20, t=60, b=40),
    )
 
    return fig
