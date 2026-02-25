"""
Module to define the data structures used in the dataset documentation process.
"""

from dataclasses import dataclass

@dataclass()
class DatacardInfo:
    """
    Structure to hold the strings that will be used in the data card for dataset documentation.
    """
    general_statistics: str
    complexity_statistics: str
    feature_statistics: str
    missing_count_per_feature: str
    imputation_methods: str
    method_comparison: str
    context: str
