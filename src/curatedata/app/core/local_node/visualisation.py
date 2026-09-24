"""
Module for creating various visualizations.
"""
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder
from typeguard import typechecked

@typechecked
def create_scatter(df: pd.DataFrame, x: str, y: str, color: str | None =None) -> px.scatter:
    """
    Returns a scatter plot of the given DataFrame using Plotly Express.

    Args:
        df (pd.DataFrame): The DataFrame containing the data to plot.
        x (str): The column name for the x-axis.
        y (str): The column name for the y-axis.
        color (str, optional): The column name for coloring the points. Defaults to None.
    Returns:
        px.scatter: A Plotly Express scatter plot object.
    """
    return px.scatter(
        df,
        x=x,
        y=y,
        color=color,
        opacity=0.6
    )

@typechecked
def create_histogram(df: pd.DataFrame, col: str, color: str | None =None) -> px.histogram:
    """
    Returns a histogram of the given DataFrame using Plotly Express.

    Args:
        df (pd.DataFrame): The DataFrame containing the data to plot.
        col (str): The column name for the histogram.
        color (str, optional): The column name for coloring the bars. Defaults to None.
    Returns:
        px.histogram: A Plotly Express histogram object.
    """
    return px.histogram(
        df,
        x=col,
        color=color,
        nbins=20,
        barmode="overlay"
    )

@typechecked
def create_box(df: pd.DataFrame, col: str, group: str | None =None) -> px.box:
    """
    Returns a box plot of the given DataFrame using Plotly Express.

    Args:
        df (pd.DataFrame): The DataFrame containing the data to plot.
        col (str): The column name for the box plot.
        group (str, optional): The column name for grouping the data. Defaults to None.
    Returns:
        px.box: A Plotly Express box plot object.
    """
    return px.box(
        df,
        y=col,
        x=group
    )

@typechecked
def create_bar(df: pd.DataFrame, col: str) -> px.bar:
    """
    Returns a bar plot of the value counts of the given column
    in the DataFrame using Plotly Express.

    Args:
        df (pd.DataFrame): The DataFrame containing the data to plot.
    Returns:
        px.bar: A Plotly Express bar plot object.
    """
    counts = df[col].value_counts().reset_index()
    counts.columns = [col, "Count"]
    return px.bar(counts, x=col, y="Count")

@typechecked
def create_violin(df: pd.DataFrame, x: str, y: str, color: str | None=None) -> px.violin:
    """
    Returns a violin plot of the given DataFrame using Plotly Express.

    Args:
        df (pd.DataFrame): The DataFrame containing the data to plot.
        x (str): The column name for the x-axis.
        y (str): The column name for the y-axis.
        color (str, optional): The column name for coloring the violins. Defaults to None.
    Returns:
        px.violin: A Plotly Express violin plot object.
    """
    return px.violin(
        df,
        x=x,
        y=y,
        color=color,
        box=True,
        points="all"
    )

@typechecked
def create_kde(df: pd.DataFrame, col: str) -> ff.create_distplot:
    """
    Returns a kernel density estimate (KDE) plot of the given column
    in the DataFrame using Plotly Figure Factory.

    Args:
        df (pd.DataFrame): The DataFrame containing the data to plot.
        col (str): The column name for the KDE plot.
    Returns:
        ff.create_distplot: A Plotly Figure Factory KDE plot object.
    """
    return ff.create_distplot(
        [df[col].dropna()],
        group_labels=[col]
    )

@typechecked
def create_lower_dimension_plot(
    df: pd.DataFrame,
    mode: str='PCA',
    color_col: str | None=None
) -> px.scatter:
    """
    Returns a scatter plot of the given DataFrame after reducing its dimensions
    using PCA or t-SNE.

    Args:
        df (pd.DataFrame): The DataFrame containing the data to plot.
        mode (str, optional): The dimensionality reduction technique to use ('PCA' or 't-SNE'). Defaults to 'PCA'.
        color_col (str, optional): The column name for coloring the points. Defaults to None.
    Returns:
        px.scatter: A Plotly Express scatter plot object.
    """
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    valid_df = df.dropna(subset=numeric_cols).reset_index(drop=True)

    cat_cols = valid_df.select_dtypes(include=['object', 'category']).columns
    encoded_df = valid_df.copy()
    for col in cat_cols:
        encoded_df[col] = LabelEncoder().fit_transform(valid_df[col].astype(str))

    features = encoded_df.select_dtypes(include='number')

    if mode == 'PCA':
        reducer = PCA(n_components=2)
    elif mode == 't-SNE':
        reducer = TSNE(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    components = reducer.fit_transform(features)

    plot_df = valid_df.copy()
    plot_df['Dim 1'] = components[:, 0]
    plot_df['Dim 2'] = components[:, 1]

    fig = px.scatter(
        plot_df,
        x='Dim 1', y='Dim 2',
        color=color_col,
        hover_data=valid_df.columns.tolist(),
        title=f"{mode} Projection"
    )

    if mode == 'PCA':
        var = reducer.explained_variance_ratio_
        fig.update_layout(
            xaxis_title=f"PC1 ({var[0]:.1%} variance explained)",
            yaxis_title=f"PC2 ({var[1]:.1%} variance explained)"
        )

    return fig
