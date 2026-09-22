"""
Module for calculating fidelity and privacy metrics for synthetic data evaluation.
Not directly used by the user, used for evaluation of the synthetic data.
"""

import re
import pandas as pd
import numpy as np
from sdmetrics.single_column import KSComplement, TVComplement, RangeCoverage, StatisticSimilarity
from sdmetrics.column_pairs import CorrelationSimilarity, ContingencySimilarity
from sdmetrics.single_table import NewRowSynthesis
from syntheval import SynthEval

def _sanitize_column_name(name: str) -> str:
    """Replace characters that break dict/metadata handling (like '.') with '_'."""
    return re.sub(r"[.\s]", "_", str(name))

def _build_column_name_map(columns: dict) -> dict:
    """Map original column names -> sanitized column names."""
    return {col: _sanitize_column_name(col) for col in columns}

def _get_metadata(columns):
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

def _renamed_copy(df: pd.DataFrame, name_map: dict) -> pd.DataFrame:
    """Return a *new* dataframe with sanitized column names, leaving the original untouched."""
    return df.rename(columns=name_map)

def calculate_fidelity_metrics(
        df_train: pd.DataFrame,
        df_generated: pd.DataFrame,
        categorical_cols: list,
        columns: dict
    ) -> dict:
    """
    Calculate fidelity metrics to compare the original and generated datasets.

    Column names with problematic characters (e.g. '.') are sanitized internally;
    the input dataframes are never mutated.

    Args:
        df_train (pd.DataFrame): The original training dataset.
        df_generated (pd.DataFrame): The generated synthetic dataset.
        categorical_cols (list): List of categorical column names.
        columns (dict): Dictionary mapping column names to their types.
    Returns:
        dict: A dictionary containing the calculated fidelity metrics.
    """
    metrics = {}

    # Build a mapping original -> sanitized, and work on renamed copies only
    name_map = _build_column_name_map(columns)
    df_train = _renamed_copy(df_train, name_map)
    df_generated = _renamed_copy(df_generated, name_map)

    categorical_cols = [name_map[c] for c in categorical_cols]
    columns = {name_map[col]: col_type for col, col_type in columns.items()}

    numerical_cols = [
        col for col, col_type in columns.items() \
            if col_type["type"] not in ["Categorical", "Binary"]
    ]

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
    values = list(metrics["tv_complement"].values())
    metrics["tv_complement"]["mean"] = np.mean(values) if values else np.nan

    # CorrelationSimilarity
    metrics["correlation_similarity"] = {}
    for i in range(len(numerical_cols)):
        for j in range(i+1, len(numerical_cols)):
            col1 = numerical_cols[i]
            col2 = numerical_cols[j]
            metrics["correlation_similarity"][f"{col1}_{col2}"] = CorrelationSimilarity.compute(
                df_train[[col1, col2]], df_generated[[col1, col2]]
            )
    metrics["correlation_similarity"]["mean"] = np.mean(
        list(metrics["correlation_similarity"].values())
    )

    # ContingencySimilarity
    metrics["contingency_similarity"] = {}
    for i in range(len(categorical_cols)):
        for j in range(i+1, len(categorical_cols)):
            col1 = categorical_cols[i]
            col2 = categorical_cols[j]
            metrics["contingency_similarity"][f"{col1}_{col2}"] = ContingencySimilarity.compute(
                df_train[[col1, col2]], df_generated[[col1, col2]]
            )
    metrics["contingency_similarity"]["mean"] = np.mean(
        list(metrics["contingency_similarity"].values())
    )

    # Range Coverage
    metrics["range_coverage"] = {}
    for col in numerical_cols:
        metrics["range_coverage"][f"{col}"] = RangeCoverage.compute(
            df_train[col], df_generated[col]
        )
    metrics["range_coverage"]["mean"] = np.mean(list(metrics["range_coverage"].values()))

    # Statistic Similarity (Compares mean only)
    metrics["statistic_similarity"] = {}
    for col in numerical_cols:
        metrics["statistic_similarity"][f"{col}"] = StatisticSimilarity.compute(
            df_train[col], df_generated[col]
        )
    metrics["statistic_similarity"]["mean"] = np.mean(
        list(metrics["statistic_similarity"].values())
    )

    return metrics

def calculate_privacy_metrics(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        df_generated: pd.DataFrame,
        columns: dict
    ) -> dict:
    """
    Calculate privacy metrics to compare the original and generated datasets.

    Args:
        df_train (pd.DataFrame): The original training dataset.
        df_test (pd.DataFrame): The original test dataset.
        df_generated (pd.DataFrame): The generated synthetic dataset.
        columns (dict): Dictionary mapping column names to their types.
    Returns:
        dict: A dictionary containing the calculated privacy metrics.
    """

    metrics = {}

    name_map = _build_column_name_map(columns)
    df_train = _renamed_copy(df_train, name_map)
    df_generated = _renamed_copy(df_generated, name_map)
    df_test = _renamed_copy(df_test, name_map)
    columns = {name_map[col]: col_type for col, col_type in columns.items()}
    categorical_cols = [
        name_map[c] for c in columns if columns[c]["type"] in ["Categorical", "Binary"]
    ]

    metadata = _get_metadata(columns)

    # Novelty Score
    metrics["novelty_score"] = NewRowSynthesis.compute(df_train, df_generated, metadata)

    syntheval_results = SynthEval(
        df_train,
        holdout_dataframe=df_test,
        cat_cols=categorical_cols,
        verbose=False,
        enable_plots=False,
        console='off'
    )

    results = syntheval_results.evaluate(df_generated, presets_file="metrics.json")

    res_dict = results.set_index("metric").to_dict("index")

    metrics["nndr"] = res_dict["avg_nndr"]["n_val"]
    metrics["priv_loss_nndr"] = res_dict["priv_loss_nndr"]["n_val"]
    metrics["dcr"] = res_dict["median_DCR"]["n_val"]
    metrics["hit_rate"] = res_dict["hit_rate"]["n_val"]
    metrics["eps_risk"] = res_dict["eps_identif_risk"]["n_val"]
    metrics["priv_loss_eps"] = res_dict["priv_loss_eps"]["n_val"]
    metrics["mia_recall"] = res_dict["mia_recall"]["val"]
    metrics["mia_precision"] = res_dict["mia_precision"]["val"]

    return metrics
