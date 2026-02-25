"""
Module for comparing patterns.
"""

from typing import Literal
import json

Occurrence = Literal["COMMON", "UNCOMMON", "RARE"]

_ALLOWED = {"COMMON", "UNCOMMON", "RARE"}

def _jaccart_similarity(features_1: set[str], features_2: set[str]) -> float:
    return len(features_1 & features_2) / len(features_1 | features_2) if len(features_1) > 0 and len(features_2) > 0 else 0

def _compare_labels(label_1: int | str, label_2: int | str) -> int:
    return label_1 == label_2

def _compare_ranges(min1: float, max1: float, min2: float, max2: float) -> float:
    overlap = max(0, min(max1, max2) - max(min1, min2))
    range_len = max(max1, max2) - min(min1, min2)
    if range_len > 0:
        return overlap / range_len
    else:
        return 0


def _compare_feature_values(features_dict_1, features_dict_2) -> float:
    common_features = set(features_dict_1.keys()) & set(features_dict_2.keys())
    if not common_features:
        return 0
    similarity = []
    for feature in common_features:
        vals1 = features_dict_1[feature]
        vals2 = features_dict_2[feature]

        if type(vals1) is not type(vals2):
            similarity.append(0)
        if isinstance(vals1, list):
            similarity.append(_jaccart_similarity(set(vals1),set(vals2)))
        elif isinstance(vals1, dict) and \
             "min" in vals1.keys() and "max" in vals1.keys():
            similarity.append(_compare_ranges(vals1["min"],vals1["max"],vals2["min"],vals2["max"]))
        else:
            similarity.append(int(vals1 == vals2))
    return sum(similarity) / len(similarity)

def _validate_occurrence(occurrence: Occurrence) -> Occurrence:
    if occurrence not in _ALLOWED:
        raise ValueError(
            f"Invalid occurrence '{occurrence}'. "
            f"Must be one of {_ALLOWED}."
        )
    return occurrence

def _compare_occurrence(occurrence_1: Occurrence, occurrence_2: Occurrence) -> float:
    occurrence_1 = _validate_occurrence(occurrence_1)
    occurrence_2 = _validate_occurrence(occurrence_2)
    if occurrence_1 == occurrence_2:
        return 1.0
    elif occurrence_1 == "UNCOMMON" or occurrence_2 == "UNCOMMON":
        return 0.5
    else:
        return 0

def compare_patterns(pattern_1: dict, pattern_2: dict):
    """
    Compare two patterns and return a similarity score between 0 and 1, 
    where 1 means the patterns are identical and 0 means they are completely different. 
    The comparison is based on the following criteria:
        - Label similarity: 1 if the labels are the same, 0 otherwise.
        - Feature similarity: Jaccard similarity between the sets of features.
        - Occurrence similarity: 1 if the occurrences are the same,
            0.5 if one of them is "UNCOMMON" and the other is "COMMON" or "RARE",
            and 0 otherwise.
        - Feature values similarity: For each common feature, compare the values.
            If the values are lists, use Jaccard similarity;
            If they are numerical, compare ranges;
            If the values are single values, compare them directly (1 if equal, 0 otherwise).
            The final similarity is the average of the similarities for each common feature.
    """

    if not _compare_labels(pattern_1["label"], pattern_2["label"]):
        return 0

    w_feature = 0.4
    w_occurrence = 0.2
    w_feature_values = 0.4

    feature_similarity = _jaccart_similarity(set(pattern_1["features"].keys()),set(pattern_2["features"].keys()))
    occurrence_similarity = _compare_occurrence(pattern_1["occurrence"],pattern_2["occurrence"])
    feature_values_similarity = _compare_feature_values(pattern_1["features"], pattern_2["features"])

    return w_feature * feature_similarity + \
           w_occurrence * occurrence_similarity + \
           w_feature_values * feature_values_similarity

########## Just testing - Remove ##########

def load_test():
    with open("src/curatedata/logs/10_56_22_25_02_2026.json", encoding="utf-8") as f:
        patterns_1 = json.load(f)["response"]["patterns"]
    with open("src/curatedata/logs/14_40_59_24_02_2026.json", encoding="utf-8") as f:
        patterns_2 = json.load(f)["response"]["patterns"]
    return patterns_1, patterns_2

def main():
    patterns_1, patterns_2 = load_test()
    for i in range(5):
        for j in range(i, 5):
            print(f'Comparing pattern {i} with pattern {j}')
            print(compare_patterns(patterns_1[i],patterns_2[j]))

###########################################

if __name__ == "__main__":
    main()
