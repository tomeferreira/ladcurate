from typing import Literal
import json

Occurrence = Literal["COMMON", "UNCOMMON", "RARE"]

_ALLOWED = {"COMMON", "UNCOMMON", "RARE"}

def _jaccart_similarity(features_1: set[str], features_2: set[str]) -> float:
    return len(features_1 & features_2) / len(features_1 | features_2) if len(features_1) > 0 and len(features_2) > 0 else 0

def _compare_labels(label_1: int | str, label_2: int | str) -> int:
    return label_1 == label_2

def _compare_ranges(range_1: list, range_2: list) -> float:
    min1, max1 = min(range_1), max(range_1)
    min2, max2 = min(range_2), max(range_2)
    overlap = max(0, min(max1, max2) - max(min1, min2))
    range_len = max(max1, max2) - min(min1, min2)
    if range_len > 0:
        return overlap / range_len
    else:
        return 0


def _compare_feature_values(features_1, features_2, feature_values_1, feature_values_2) -> float:
    common_features = set(features_1) & set(features_2)
    if not common_features:
        return 0
    similarity = []
    for feature in common_features:
        idx1 = features_1.index(feature)
        idx2 = features_2.index(feature)

        vals1 = feature_values_1[idx1]
        vals2 = feature_values_2[idx2]

        if type(vals1) is not type(vals2):
            similarity.append(0)
        if isinstance(vals1, list):
            if len(vals1) > 2 or len(vals2) > 2 or isinstance(vals1[0], str):
                similarity.append(_jaccart_similarity(set(vals1),set(vals2)))
            else:
                similarity.append(_compare_ranges(vals1,vals2))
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

    if not _compare_labels(pattern_1["label"], pattern_2["label"]):
        return 0

    w_feature = 0.4
    w_occurrence = 0.2
    w_feature_values = 0.4

    feature_similarity = _jaccart_similarity(set(pattern_1["features"]),set(pattern_2["features"]))
    occurrence_similarity = _compare_occurrence(pattern_1["occurrence"],pattern_2["occurrence"])
    feature_values_similarity = _compare_feature_values(pattern_1["features"], pattern_2["features"], pattern_1["feature_values"], pattern_2["feature_values"])

    return w_feature * feature_similarity + \
           w_occurrence * occurrence_similarity + \
           w_feature_values * feature_values_similarity

########## Just testing - Remove ##########

def load_test():
    with open("prompts\\logs\\17_37_37_19_02_2026.json", encoding="utf-8") as f:
        patterns_1 = json.load(f)["response"]["patterns"]
    with open("prompts\\logs\\17_46_31_19_02_2026.json", encoding="utf-8") as f:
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
