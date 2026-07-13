import re
import pandas as pd
import numpy as np
from sdmetrics.single_column import KSComplement, TVComplement, RangeCoverage, StatisticSimilarity
from sdmetrics.column_pairs import CorrelationSimilarity, ContingencySimilarity
from sdmetrics.single_table import NewRowSynthesis


def sanitize_column_name(name: str) -> str:
    """Replace characters that break dict/metadata handling (like '.') with '_'."""
    return re.sub(r"[.\s]", "_", str(name))


def build_column_name_map(columns: dict) -> dict:
    """Map original column names -> sanitized column names."""
    return {col: sanitize_column_name(col) for col in columns}

def get_metadata(columns: dict, name_map: dict = None) -> dict:
    metadata = {
        "primary_key": "",
        "columns": {}
    }
    for column, col_type in columns.items():
        key = name_map[column] if name_map else column
        metadata["columns"][key] = {}
        if col_type["type"] in ["Categorical", "Binary"]:
            metadata["columns"][key]["sdtype"] = "categorical"
        else:
            metadata["columns"][key]["sdtype"] = "numerical"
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
    """
    metrics = {}

    # Build a mapping original -> sanitized, and work on renamed copies only
    name_map = build_column_name_map(columns)
    df_train = _renamed_copy(df_train, name_map)
    df_generated = _renamed_copy(df_generated, name_map)
    categorical_cols = [name_map[c] for c in categorical_cols]
    columns = {name_map[col]: col_type for col, col_type in columns.items()}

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
            pair_continuous_cols = [c for c in (col1, col2) if c in numerical_cols]
            metrics["contingency_similarity"][f"{col1}_{col2}"] = ContingencySimilarity.compute(
                df_train[[col1, col2]], df_generated[[col1, col2]],
                continuous_column_names=pair_continuous_cols
            )
    metrics["contingency_similarity"]["mean"] = np.mean(list(metrics["contingency_similarity"].values()))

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
    metrics["statistic_similarity"]["mean"] = np.mean(list(metrics["statistic_similarity"].values()))

    return metrics

def calculate_privacy_metrics(
        df_train: pd.DataFrame,
        df_generated: pd.DataFrame,
        columns: dict
    ) -> dict:
    """
    Calculate privacy metrics to compare the original and generated datasets.
    """
    metrics = {}

    name_map = build_column_name_map(columns)
    df_train = _renamed_copy(df_train, name_map)
    df_generated = _renamed_copy(df_generated, name_map)

    metadata = get_metadata(columns, name_map)

    # Novelty Score
    metrics["novelty_score"] = NewRowSynthesis.compute(df_train, df_generated, metadata)

    return metrics

