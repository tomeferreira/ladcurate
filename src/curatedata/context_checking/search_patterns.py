"""
Module for searching patterns in datasets.
"""

import pandas as pd
from typeguard import typechecked

@typechecked
def search_patterns_in_dataset(patterns: list, dataset: pd.DataFrame):
    """
    Search for patterns in the dataset and return a dictionary with pattern information, including:
        - count: number of occurrences of the pattern
        - percentage: percentage of occurrences of the pattern
        - count_not_label: number of occurrences of the pattern without considering the label
        - accuracy: percentage of occurrences that match the label
                    among the rows that match the features of the pattern
        - features: the features of the pattern
        - matching_rows: a sample of the rows that match the pattern
    """

    pattern_info = dict()

    for pattern in patterns:
        mask = pd.Series(True, index=dataset.index)

        for feature_name, feature_values in pattern["features"].items():

            if isinstance(feature_values, list):
                mask = mask & dataset[feature_name].isin(feature_values)
            elif isinstance(feature_values, dict) and \
                 "min" in feature_values and "max" in feature_values:
                min_val = feature_values["min"]
                max_val = feature_values["max"]

                mask = mask & (dataset[feature_name] >= min_val) & (dataset[feature_name] <= max_val)
            else:
                mask = mask & (dataset[feature_name] == feature_values)

        count = mask.sum()

        df_occurrence = dataset[mask]

        pattern_info[pattern["description"]] = {
            "occurrence": pattern["occurrence"],
            "count": count,
            "percentage": count/len(dataset)*100,
            "features": pattern["features"],
            "matching_rows": df_occurrence.head().to_dict(orient="records")
        }

    return pattern_info
