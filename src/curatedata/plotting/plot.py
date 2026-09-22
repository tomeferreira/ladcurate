"""
Module for visualisations.
"""

import pandas as pd
import plotly.graph_objects as go
from typeguard import typechecked

@typechecked
def performance_comparison(
        scores: dict[str, float],
        x_title: str,
        y_title: str
    ) -> go.Figure:
    """
    Function to plot a performance comparison bar chart based on the provided scores.
    
    Args:
        scores (dict[str, float]): Dictionary of scores to plot, where keys are the \
                                   categories and values are the corresponding scores.
        x_title (str): Name of categories (x-axis)
        y_title (str): Scores (y-axis)
    Returns:
        go.Figure: A Plotly figure object containing the \
                   visualisation of the performance comparison.
    """

    df = pd.DataFrame(
        scores.items(),
        columns=[x_title, y_title]
    )

    fig = go.Figure(
        data=[
            go.Bar(
                x=df[x_title],
                y=df[y_title],
                name=y_title
            )
        ]
    )

    fig.update_layout(
        title="Performance Comparison",
        xaxis=dict(
            title=x_title,
            tickangle=45
        ),
        yaxis=dict(
            title=y_title,
            range=[0.9*min(df[y_title]), 1.05*max(df[y_title])]
        ),
        template="plotly_white"
    )

    return fig

@typechecked
def pareto_curve(
        scores: dict[str,float],
        x_title: str,
        y_title: str
    ) -> go.Figure:
    """
    Function to plot a Pareto curve based on the provided scores.
    
    Args:
        scores (dict[str, float]): Dictionary of scores to plot, where keys are the \
                                    categories and values are the corresponding scores.
        x_title (str): Name of categories (x-axis)
        y_title (str): Scores (y-axis)
    Returns:
        go.Figure: A Plotly figure object containing the visualisation of the Pareto curve.
    """

    df = pd.DataFrame(
        scores.items(),
        columns=[x_title, y_title]
    )

    df = df.sort_values(y_title, ascending=False)

    df["Cumulative %"] = df[y_title].cumsum() / df[y_title].sum() * 100

    fig = go.Figure()

    # Bar chart (scores)
    fig.add_trace(
        go.Bar(
            x=df[x_title],
            y=df[y_title],
            name=y_title,
            yaxis="y1"
        )
    )

    # Cumulative curve
    fig.add_trace(
        go.Scatter(
            x=df[x_title],
            y=df["Cumulative %"],
            name="Cumulative %",
            yaxis="y2",
            mode="lines+markers"
        )
    )

    # 80% reference line
    fig.add_trace(
        go.Scatter(
            x=df[x_title],
            y=[80] * len(df),
            name="80% Threshold",
            yaxis="y2",
            mode="lines",
            line=dict(dash="dash")
        )
    )

    fig.update_layout(
        title="Pareto Curve",
        xaxis=dict(
            title=x_title,
            tickangle=45
        ),
        yaxis=dict(
            title=y_title
        ),
        yaxis2=dict(
            title="Cumulative %",
            overlaying="y",
            side="right",
            range=[0, 100]
        ),
        legend=dict(
            x=0.01,
            y=0.99
        ),
        template="plotly_white"
    )

    return fig
