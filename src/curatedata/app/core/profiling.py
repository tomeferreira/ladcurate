import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import pandas as pd
import missingno as msno
from sklearn.cluster import HDBSCAN, DBSCAN, OPTICS
from sklearn.tree import DecisionTreeClassifier

from src.curatedata.llm.prompt_context import get_context_patterns
from src.curatedata.llm.search_patterns import search_patterns_in_dataset, get_not_detected_patterns
from src.curatedata.loggers.loggers import RunLogger

def get_overview(report_table: dict) -> list[dict,dict]:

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
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(correlation_matrix,
                annot=True,
                cmap="coolwarm",
                fmt=".2f",
                linewidths=0.5,
                ax=ax)
    fig.tight_layout()
    return fig

def generate_context_patterns(
        llm_model: str,
        dataset_name: str,
        context: dict,
        logger: RunLogger,
        report: str,
        dataset: pd.DataFrame
    ) -> tuple[dict, list]:
    llm_patterns = get_context_patterns(
        llm_model=llm_model,
        dataset_name=dataset_name,
        context=context,
        logger=logger,
        report=report
    )

    context_report = search_patterns_in_dataset(
        patterns=llm_patterns["patterns"],
        dataset=dataset
    )

    return llm_patterns, context_report


def find_undetected_patterns(
        patterns: list,
        df: pd.DataFrame,
        method_chosen_and_params: dict,
    ) -> dict:
    info = {}

    if method_chosen_and_params["method"] == "DecisionTree":
        method = DecisionTreeClassifier(**method_chosen_and_params.get("params",{}))
    elif method_chosen_and_params["method"] == "HDBSCAN" \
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

def get_numeric_feature_stats(stats: dict):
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

def get_categorical_feature_stats(stats: dict):
    return {
        "summary_metrics": {
            "Metric": ["Distinct (%)", "Missing (%)"],
            "Value": [f"{stats['n_distinct']} ({round(stats['p_distinct']*100,3)} %)"]
        }
    }

def create_feature_histogram(df, feature):
    fig = px.histogram(df, x=feature, nbins=20, title=f"Distribution of {feature}")
    fig.update_layout(margin={"t":30})
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Count")
    fig.update_traces(marker_color="#2a2a2a", opacity=0.7)
    fig.update_layout(showlegend=False)
    return fig

def create_interactions_plot(
    df,
    x,
    y
):
    return px.scatter(df, x=x, y=y, opacity=0.6, title=f"{x} vs {y}")

def generate_missing_data_figure(df, plot_type: str):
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

def get_automatic_problems(state) -> pd.DataFrame:

    alerts = state.report.get_description().alerts
    data = {
        "Problem": [str(alert) for alert in alerts],
    }

    return pd.DataFrame(data)
