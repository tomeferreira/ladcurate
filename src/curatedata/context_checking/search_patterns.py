"""
Module for searching patterns in datasets.
"""

# import json
import pandas as pd

# from ..dataset_documentation.data_card import DataCard

# def load_test():
#     """
#     Just testing - Remove
#     """
#     with open("src\\curatedata\\logs\\12_53_19_24_02_2026.json", encoding="utf-8") as f:
#         patterns = json.load(f)["response"]["patterns"]
#     return patterns

# def load_dataset(path):
#     """
#     Just testing - Remove
#     """
#     return pd.read_csv(path)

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

        mask_final = mask & (dataset[dataset.columns[-1]] == pattern["label"])


        count_not_label = mask.sum()
        count = mask_final.sum()

        df_occurrence = dataset[mask_final]

        pattern_info[pattern["description"]] = {
            "count": count,
            "percentage": count/len(dataset)*100,
            "count_not_label": count_not_label,
            "accuracy": count/count_not_label*100 if count_not_label > 0 else 0,
            "features": pattern["features"],
            "matching_rows": df_occurrence.head().to_dict(orient="records")
        }

    return pattern_info

# if __name__ == "__main__":
#     card = DataCard("bccoimbra")
#     patterns = load_test()
#     pattern_dict = search_patterns_in_dataset(patterns, load_dataset("datasets\\bccoimbra.csv"))
#     print(pattern_dict)
#     card.update_context_checking(pattern_dict)
#     card.render()
