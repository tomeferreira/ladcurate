import pandas as pd
import numpy as np
from sdmetrics.single_column import KSComplement, TVComplement, RangeCoverage, StatisticSimilarity
from sdmetrics.column_pairs import CorrelationSimilarity, ContingencySimilarity
from sdmetrics.single_table import NewRowSynthesis, DCROverfittingProtection

def get_metadata(columns: dict) -> dict:
    # column_list = list(columns.keys())
    metadata = {
        "primary_key": "",
        "columns": {}
    }
    for column, col_type in columns.items():
        metadata["columns"][column] = {}
        if col_type["type"] in ["Categorical", "Binary"]:
            metadata["columns"][column]["sdtype"] = "categorical"
        else:
            metadata["columns"][column]["sdtype"] = "numerical"
    return metadata

def calculate_fidelity_metrics(
        df_train: pd.DataFrame,
        df_generated: pd.DataFrame,
        categorical_cols: list,
        columns: dict
    ) -> dict:
    """
    Calculate fidelity metrics to compare the original and generated datasets.

    Args:
        df_train (pd.DataFrame): The original train dataset.
        df_generated (pd.DataFrame): The generated dataset.

    Returns:
        dict: A dictionary containing the calculated metrics.
    """
    metrics = {}

    numerical_cols = [
        col for col, col_type in columns.items() if col_type["type"] not in ["Categorical", "Binary"]
    ]

    columns_list = list(columns.keys())

    # KS
    metrics["ks"] = {}
    for col in numerical_cols:
        metrics["ks"][f"{col}"] = KSComplement.compute(
            df_train[col], df_generated[col]
        )
    metrics["ks"]["mean"] = np.mean(list(metrics["ks"].values()))

    # TVComplement (categorical)
    metrics["tv_complement"] = {}
    for col in categorical_cols:
        metrics["tv_complement"][f"{col}"] = TVComplement.compute(
            df_train[col], df_generated[col]
        )
    metrics["tv_complement"]["mean"] = np.mean(list(metrics["tv_complement"].values()))

    # CorrelationSimilarity
    metrics["correlation_similarity"] = {}
    for i in range(len(numerical_cols)):
        for j in range(i+1, len(numerical_cols)):
            col1 = numerical_cols[i]
            col2 = numerical_cols[j]
            metrics["correlation_similarity"][f"{col1}_{col2}"] = CorrelationSimilarity.compute(
                df_train[[col1, col2]], df_generated[[col1, col2]]
            )
    metrics["correlation_similarity"]["mean"] = np.mean(list(metrics["correlation_similarity"].values()))

    # ContingencySimilarity
    metrics["contingency_similarity"] = {}
    for i in range(len(columns_list)):
        for j in range(i+1, len(columns_list)):
            col1 = columns_list[i]
            col2 = columns_list[j]
            metrics["contingency_similarity"][f"{col1}_{col2}"] = ContingencySimilarity.compute(
                df_train[[col1, col2]], df_generated[[col1, col2]]
            )
    metrics["contingency_similarity"]["mean"] = np.mean(list(metrics["contingency_similarity"].values()))

    # Range Coverage
    metrics["range_coverage"] = {}
    for col in numerical_cols:
        metrics["range_coverage"][f"{col}"] = RangeCoverage.compute(
            df_train[col], df_generated[col]
        )
    metrics["range_coverage"]["mean"] = np.mean(list(metrics["range_coverage"].values()))

    # Statistic Similarity
    metrics["statistic_similarity"] = {}
    for col in numerical_cols:
        metrics["statistic_similarity"][f"{col}"] = StatisticSimilarity.compute(
            df_train[col], df_generated[col]
        )
    metrics["statistic_similarity"]["mean"] = np.mean(list(metrics["statistic_similarity"].values()))

    return metrics

def calculate_privacy_metrics(
        df_train: pd.DataFrame,
        df_generated: pd.DataFrame,
        df_test: pd.DataFrame,
        columns: dict
    ) -> dict:
    """
    Calculate privacy metrics to compare the original and generated datasets.

    Args:
        df_original (pd.DataFrame): The original dataset.
        df_generated (pd.DataFrame): The generated dataset.

    Returns:
        dict: A dictionary containing the calculated metrics.
    """
    metrics = {}

    metadata = get_metadata(columns)

    # Overfitting Protection Score
    metrics["overfitting_protection_score"] = DCROverfittingProtection.compute(
        df_train,
        df_generated,
        df_test,
        metadata
    )

    # Novelty Score
    metrics["novelty_score"] = NewRowSynthesis.compute(df_train, df_generated, metadata)

    return metrics

