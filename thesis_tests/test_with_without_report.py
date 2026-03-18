import os
import pandas as pd
import numpy as np

from src.curatedata.context_checking.context_pipeline import check_context_single_llm

def test_with_without_report():
    print("Testing without report:")
    percentages_without = []
    accuracies_without = []
    for file in os.listdir("datasets"):
        dataset = pd.read_csv(os.path.join("datasets", file))
        dataset_name = file.split(".")[0]
        if dataset_name in ["liver"]:
            continue
        patterns = check_context_single_llm(dataset, prompt_dataset_info_path=f"src\\curatedata\\resources\\prompts\\dataset_info\\{dataset_name}.json", with_report=False)
        for _, results in patterns.items():
            percentages_without.append(results["percentage"])
            if results["percentage"] > 0:
                accuracies_without.append(results["accuracy"])
        print("\n")
    print("\nTesting with report:")
    percentages_with = []
    accuracies_with = []
    for file in os.listdir("datasets"):
        dataset = pd.read_csv(os.path.join("datasets", file))
        dataset_name = file.split(".")[0]
        if dataset_name not in ["thoracic"]:
            continue
        patterns = check_context_single_llm(dataset, prompt_dataset_info_path=f"src\\curatedata\\resources\\prompts\\dataset_info\\{dataset_name}.json", with_report=True)
        for _,results in patterns.items():
            percentages_with.append(results["percentage"])
            if results["percentage"] > 0:
                accuracies_with.append(results["accuracy"])
        print("\n")

    print("*"*50)
    print("\nPercentages without report:", np.mean(percentages_without))
    print("Percentages with report:", np.mean(percentages_with))
    print("*"*50)
    print("\nAccuracies without report:", np.mean(accuracies_without))
    print("Accuracies with report:", np.mean(accuracies_with))


    return

if __name__ == "__main__":
    test_with_without_report()
