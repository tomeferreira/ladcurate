"""
Module to define data structures for dataset statistics.
"""

from dataclasses import dataclass

@dataclass(frozen=True)
class DatasetStatistics:
    """
    Data structure to hold various statistics about a dataset,
    to be used in the data card for data profiling.
    """
    n_rows: int
    n_features: int
    feature_types: dict[str, str]
    missing_values_count: int
    missing_values_percentage: float
    duplicate_rows_count: int
    duplicate_rows_percentage: float
    missing_values_count_per_feature: dict[str, int]
    missing_values_percentage_per_feature: dict[str, float]
    numeric_summary: dict[str, dict[str, float]]
    categorical_summary: dict
    n_classes: int | None = None
    complexity_metrics: dict[str, float] | None = None
