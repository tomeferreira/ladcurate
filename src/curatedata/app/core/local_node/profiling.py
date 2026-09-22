"""
Module for the profiling of a local node dataset.
"""
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import pandas as pd
import missingno as msno
from sklearn.cluster import HDBSCAN, DBSCAN, OPTICS
from typeguard import typechecked

from src.curatedata.llm.prompt_context import get_context_patterns
from src.curatedata.llm.search_patterns import search_patterns_in_dataset, get_not_detected_patterns
from src.curatedata.loggers.loggers import RunLogger

@typechecked
def get_overview(report_table: dict) -> tuple[dict,dict]:
    """
    Function to extract overview and variable information from the profiling report table.

    Args:
        report_table (dict): A dictionary containing profiling report data.
    Returns:
        tuple: A tuple containing two dictionaries:
            - overview_data (dict): Overview metrics and their values.
            - variable_data (dict): Variable type metrics and their values.
    """

    overview_data = {
        "Metric": ["Features", "Samples", "Missing Cells",
                   "Missing (%)", "Duplicate Rows", "Duplicate Rows (%)"],
        "Value": [
            report_table["n_var"],
            report_table["n"],
            report_table["n_cells_missing"],
            round(report_table["p_cells_missing"] * 100, 3),
            report_table["n_duplicates"],
            round(report_table["p_duplicates"], 3),
        ]
    }

    variable_data = {
        "Metric": ["Numeric Features", "Categorical Features"],
        "Value": [
            report_table["types"]["Numeric"],
            report_table["types"]["Categorical"]
        ]
    }

    return overview_data, variable_data

def create_correlation_heatmap(correlation_matrix):
    """
    Function to create a heatmap visualization of the correlation matrix.

    Args:
        correlation_matrix (object): The correlation matrix.
    Returns:
        matplotlib.figure.Figure: A figure object containing the heatmap.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(correlation_matrix,
                annot=True,
                cmap="coolwarm",
                fmt=".2f",
                linewidths=0.5,
                ax=ax)
    fig.tight_layout()
    return fig

@typechecked
def generate_context_patterns(
        llm_model: str,
        dataset_name: str,
        context: dict,
        logger: RunLogger,
        dataset: pd.DataFrame
    ) -> tuple[dict, list]:
    """
    Function to generate context patterns using a language model and
    search for them in the dataset.

    Args:
        llm_model (str): The language model to use for generating patterns.
        dataset_name (str): The name of the dataset.
        context (dict): Contextual information for pattern generation.
        logger (RunLogger): Logger for logging information.
        dataset (pd.DataFrame): The dataset to search for patterns.
    Returns:
        tuple: A tuple containing:
            - llm_patterns (dict): Patterns identified by the language model.
            - context_report (list): List of patterns found in the dataset.
    """
    llm_patterns = get_context_patterns(
        llm_model=llm_model,
        dataset_name=dataset_name,
        context=context,
        logger=logger
    )

    context_report = search_patterns_in_dataset(
        patterns=llm_patterns["patterns"],
        dataset=dataset
    )

    return llm_patterns, context_report

@typechecked
def find_undetected_patterns(
        patterns: list,
        df: pd.DataFrame,
        method_chosen_and_params: dict,
    ) -> dict:
    """
    Function to find undetected patterns in the dataset using a specified clustering method.

    Args:
        patterns (list): List of patterns to search using their features.
        df (pd.DataFrame): The dataset to search for patterns.
        method_chosen_and_params (dict): Dictionary containing the chosen \
                                         clustering method and its parameters.
    Returns:
        dict: A dictionary containing the undetected patterns (clusters) \
              for each pattern description.
    """
    info = {}

    if method_chosen_and_params["method"] == "HDBSCAN" \
        or method_chosen_and_params["method"] == "":
        method = HDBSCAN(**method_chosen_and_params.get("params",{}), copy=True)
    elif method_chosen_and_params["method"] == "DBSCAN":
        method = DBSCAN(**method_chosen_and_params.get("params",{}))
    elif method_chosen_and_params["method"] == "OPTICS":
        method = OPTICS(**method_chosen_and_params.get("params",{}))
    else:
        raise ValueError(f"Unsupported method: {method_chosen_and_params['method']}")

    for pattern in patterns:
        patterns = get_not_detected_patterns(
            pattern=pattern,
            dataset=df,
            mode="cluster" if df.isna().sum().sum() == 0 else "tree",
            detection_method=method
        )
        info[pattern["description"]] = patterns
    return info

@typechecked
def get_numeric_feature_stats(stats: dict) -> dict:
    """
    Function to extract numeric feature statistics from the profiling report.

    Args:
        stats (dict): A dictionary containing part of the profilling report.
    Returns:
        dict: A dictionary containing summary metrics and descriptive statistics \
              for the numeric feature.
    """
    return {
        "summary_metrics": {
            "Metric": ["Distinct (%)", "Missing (%)", "Infinite (%)", "Zeros (%)", "Negative (%)"],
            "Value": [
                f"{stats['n_distinct']} ({round(stats['p_distinct']*100,3)} %)",
                f"{stats['n_missing']} ({round(stats['p_missing']*100,3)} %)",
                f"{stats['n_infinite']} ({round(stats['p_infinite']*100,3)} %)",
                f"{stats['n_zeros']} ({round(stats['p_zeros']*100,3)} %)",
                f"{stats['n_negative']} ({round(stats['p_negative']*100,3)} %)"
            ]
        },
        "descriptive_stats": {
            "Metric": ["Mean", "Std", "Min", "25%", "50%", "75%", "Max"],
            "Value": [
                round(stats["mean"],3),
                round(stats["std"],3),
                round(stats["min"],3),
                round(stats["25%"],3),
                round(stats["50%"],3),
                round(stats["75%"],3),
                round(stats["max"],3)
            ]
        }
    }

@typechecked
def get_categorical_feature_stats(stats: dict) -> dict:
    """
    Function to extract categorical feature statistics from the profiling report.

    Args:
        stats (dict): A dictionary containing part of the profilling report.
    Returns:
        dict: A dictionary containing summary metrics for the categorical feature.
    """
    return {
        "summary_metrics": {
            "Metric": ["Distinct (%)", "Missing (%)"],
            "Value": [f"{stats['n_distinct']} ({round(stats['p_distinct']*100,3)} %)"]
        }
    }

@typechecked
def create_feature_histogram(df: pd.DataFrame, feature: str) -> px.histogram:
    """
    Function to create a histogram visualization for a specific feature in the dataset.

    Args:
        df (pd.DataFrame): The dataset containing the feature.
        feature (str): The name of the feature to visualize.
    Returns:
        plotly.express.histogram: A histogram plot of the specified feature.
    """
    fig = px.histogram(df, x=feature, nbins=20, title=f"Distribution of {feature}")
    fig.update_layout(margin={"t":30})
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Count")
    fig.update_traces(marker_color="#2a2a2a", opacity=0.7)
    fig.update_layout(showlegend=False)
    return fig

@typechecked
def create_interactions_plot(
    df: pd.DataFrame,
    x: str,
    y: str
) -> px.scatter:
    """
    Function to create a scatter plot visualization for 
    interactions between two features in the dataset.

    Args:
        df (pd.DataFrame): The dataset containing the features.
        x (str): The name of the feature to plot on the x-axis.
        y (str): The name of the feature to plot on the y-axis.
    Returns:
        plotly.express.scatter: A scatter plot of the specified features.
    """
    return px.scatter(df, x=x, y=y, opacity=0.6, title=f"{x} vs {y}")

@typechecked
def generate_missing_data_figure(df: pd.DataFrame, plot_type: str) -> plt.Figure:
    """
    Function to generate a figure visualizing missing data in the dataset.

    Args:
        df (pd.DataFrame): The dataset to visualize.
        plot_type (str): The type of plot to generate. Options are "matrix", "bar", "heatmap", or "dendrogram".
    Returns:
        matplotlib.figure.Figure: A figure object containing the missing data visualization.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    if plot_type == "matrix":
        msno.matrix(df, ax=ax, fontsize=8)
    elif plot_type == "bar":
        msno.bar(df, ax=ax, fontsize=8)
    elif plot_type == "heatmap":
        msno.heatmap(df, ax=ax, fontsize=8)
    elif plot_type == "dendrogram":
        msno.dendrogram(df, ax=ax, fontsize=8)
    fig.tight_layout(pad=4.0)
    return fig

@typechecked
def get_automatic_problems(state) -> pd.DataFrame:
    """
    Function to extract automatic problems from the profiling report 
    and return them as a DataFrame.

    Args:
        state (dict): A dictionary containing state information.
    Returns:
        pd.DataFrame: A DataFrame containing the automatic problems detected in the dataset.
    """

    alerts = state["report"].alerts
    data = {
        "Problem": [str(alert) for alert in alerts],
    }

    return pd.DataFrame(data)
