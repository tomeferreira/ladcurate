import json
import pandas as pd

def load_test():
    """
    Just testing - Remove
    """
    with open("prompts\\logs\\17_37_37_19_02_2026.json", encoding="utf-8") as f:
        patterns_1 = json.load(f)["response"]["patterns"]
    with open("prompts\\logs\\17_46_31_19_02_2026.json", encoding="utf-8") as f:
        patterns_2 = json.load(f)["response"]["patterns"]
    return patterns_1, patterns_2

def load_dataset(path):
    """
    Just testing - Remove
    """
    return pd.read_csv(path)

def search_patterns_in_dataset(patterns: list, dataset: pd.DataFrame):

    pattern_info = dict()

    for pattern in patterns:
        mask = pd.Series(True, index=dataset.index)

        for feature_idx, feature_name in enumerate(pattern["features"]):
            feature_values = pattern["feature_values"][feature_idx]
            if isinstance(feature_values, list):
                if len(feature_values) > 2 or isinstance(feature_values[0], str):
                    mask = mask & dataset[feature_name].isin(feature_values)
                else:
                    min_val = min(feature_values)
                    max_val = max(feature_values)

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
            "feature_values": pattern["feature_values"],
            "matching_rows": df_occurrence.head().to_dict(orient="records")
        }

    return pattern_info

if __name__ == "__main__":
    patterns_1, _ = load_test()
    print(search_patterns_in_dataset(patterns_1, load_dataset("datasets\\bccoimbra.csv")))
