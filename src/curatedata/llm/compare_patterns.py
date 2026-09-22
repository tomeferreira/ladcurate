"""
Module for comparing patterns.
"""

from typing import Literal
from typeguard import typechecked

Occurrence = Literal["FREQUENT", "INFREQUENT"]

@typechecked
def _jaccart_similarity(features_1: set, features_2: set) -> float:
    if len(features_1) == 0 and len(features_2) == 0:
        raise ValueError("Empty sets are not valid.")
    return len(features_1 & features_2) / len(features_1 | features_2)

@typechecked
def _compare_ranges(min1: float, max1: float, min2: float, max2: float) -> float:
    if min1 == max1 or min2 == max2:
        raise ValueError("Empty ranges are not valid.")
    overlap = max(0, min(max1, max2) - max(min1, min2))
    range_len = max(max1, max2) - min(min1, min2)
    if range_len > 0:
        return overlap / range_len
    else:
        return 0

@typechecked
def _compare_feature_values(features_dict_1, features_dict_2) -> float:
    if not features_dict_1 and not features_dict_2:
        raise ValueError("Empty sets are not valid.")
    common_features = set(features_dict_1.keys()) & set(features_dict_2.keys())
    if not common_features:
        return 0
    similarity = []
    for feature in common_features:
        vals1 = features_dict_1[feature]
        vals2 = features_dict_2[feature]

        if type(vals1) is not type(vals2):
            similarity.append(0)
        elif isinstance(vals1, list):
            similarity.append(_jaccart_similarity(set(vals1),set(vals2)))
        elif isinstance(vals1, dict) and \
             "min" in vals1.keys() and "max" in vals1.keys():
            similarity.append(_compare_ranges(vals1["min"],vals1["max"],vals2["min"],vals2["max"]))
        else:
            similarity.append(int(vals1 == vals2))
    return sum(similarity) / len(set(features_dict_1.keys()) | set(features_dict_2.keys()))

@typechecked
def _compare_occurrence(occurrence_1: Occurrence, occurrence_2: Occurrence) -> float:
    if occurrence_1 == occurrence_2:
        return 1.0
    else:
        return 0

@typechecked
def compare_patterns(pattern_1: dict, pattern_2: dict):
    """
    Compare two patterns and return a similarity score between 0 and 1, 
    where 1 means the patterns are identical and 0 means they are completely different. 
    The comparison is based on the following criteria:
        - Feature values similarity: For each common feature, compare the values.
            If the values are lists, use Jaccard similarity;
            If they are numerical, compare ranges;
            If the values are single values, compare them directly (1 if equal, 0 otherwise).
            The final similarity is the sum of the similarities divided by the number of \
                features present in the union of both feature sets.
    
    Args:
        pattern_1 (dict): The first pattern to compare.
        pattern_2 (dict): The second pattern to compare.
    Returns:
        float: A similarity score between 0 and 1.
    """

    return _compare_feature_values(pattern_1["features"], pattern_2["features"])
