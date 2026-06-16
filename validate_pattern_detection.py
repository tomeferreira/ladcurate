import os
import json
import pandas as pd
import numpy as np

from src.curatedata.llm.prompt_context import get_context_patterns
from src.curatedata.llm.search_patterns import search_patterns_in_dataset
from src.curatedata.llm.compare_patterns import compare_patterns
from src.curatedata.utils.helpers import load_config
from src.curatedata.loggers.loggers import RunLogger

config = load_config()

N_RUNS = 30

# Diabetes
# CONTEXT_JSON_PATH = "dataset_context\\diabetes.json"
# DATASET_PATH = "sim_fed_datasets_diabetes\\diabetes_012_health_indicators_BRFSS2015.csv"
# GROUND_TRUTH_PATH = "ground_truth\\diabetes.json"
# LOG_DIR = "pattern_validation\\diabetes"
# FOLDER_NAME = "diabetes"
# Titanic
# CONTEXT_JSON_PATH = "dataset_context\\titanic.json"
# DATASET_PATH = "datasets_validation_patterns\\titanic.csv"
# GROUND_TRUTH_PATH = "ground_truth\\titanic.json"
# LOG_DIR = "pattern_validation\\titanic"
# FOLDER_NAME = "titanic"
# Heart
# CONTEXT_JSON_PATH = "dataset_context\\heart_disease.json"
# DATASET_PATH = "datasets_validation_patterns\\heart.csv"
# GROUND_TRUTH_PATH = "ground_truth\\heart.json"
# LOG_DIR = "pattern_validation\\heart"
# FOLDER_NAME = "heart"
# Bccoimbra
CONTEXT_JSON_PATH = "dataset_context\\bccoimbra.json"
DATASET_PATH = "datasets_validation_patterns\\bccoimbra.csv"
GROUND_TRUTH_PATH = "ground_truth\\bccoimbra.json"
LOG_DIR = "pattern_validation\\bccoimbra"
FOLDER_NAME = "bccoimbra"

def _save_patterns(patterns, iteration):
    os.makedirs(f"{LOG_DIR}/{iteration}", exist_ok=True)
    with open(f"{LOG_DIR}/{iteration}/patterns.json", "w", encoding="utf-8") as f:
        json.dump(patterns, f, indent=4)

def _save_similarity_matrix(similarity_matrix, iteration):
    os.makedirs(f"{LOG_DIR}/{iteration}", exist_ok=True)
    with open(f"{LOG_DIR}/{iteration}/similarity_matrix.json", "w", encoding="utf-8") as f:
        json.dump(similarity_matrix, f, indent=4)

def _save_pattern_info(patterns_info, iteration):
    os.makedirs(f"{LOG_DIR}/{iteration}", exist_ok=True)
    with open(f"{LOG_DIR}/{iteration}/patterns_info.json", "w", encoding="utf-8") as f:
        json.dump(patterns_info, f, indent=4)

def process_similarity_matrix(similarity_matrix, ground_truth_patterns):

    similarity = {
        "Perfect Matches": 0,
        "Mostly Similar Matches": 0,
        "Partially Similar Matches": 0,
        "Pattern not found": 0,
        "Extra Pattern": 0
    }

    for i in range(len(ground_truth_patterns)):
        best_pattern = max([matrix[i] for matrix in similarity_matrix])
        if best_pattern == 1:
            similarity["Perfect Matches"] += 1
        elif best_pattern >= 0.6:
            similarity["Mostly Similar Matches"] += 1
        elif best_pattern >= 0.35:
            similarity["Partially Similar Matches"] += 1
        else:
            similarity["Pattern not found"] += 1

    for row in similarity_matrix:
        if max(row) < 0.35:
            similarity["Extra Pattern"] += 1

    return similarity

def main():
    llm_model = config["llm_agents"]["pattern"]
    dataset_name = "Diabetes Health Indicators Dataset"

    with open(CONTEXT_JSON_PATH, "r", encoding="utf-8") as f:
        info = json.load(f)

    columns = info["Features"]
    context_features = [
        (
            f"{key} -> {col['type']} ({col['description']} {{{col['categories']}}})"
            if col["type"] in ["Categorical", "Binary"]
            else
            f"{key} -> {col['type']} ({col['description']})"
        )
        for key, col in columns.items()
    ]
    context = {
        "Context": info["Context"],
        "Features": context_features
    }
    logger = RunLogger()
    df = pd.read_csv(DATASET_PATH)

    for col in df.columns:
        if columns[col]["type"] in ["Categorical", "Binary", "Continuous Integer"]:
            if isinstance(df[col][0], np.floating):
                df[col] = df[col].astype(int)

    logger.set_active_dataset(df.to_csv(index=False).encode(), "initial")
    logger.save_dataset_version(df, "initial")

    #########################
    # Get patterns from LLM #
    #########################

    for i in range(N_RUNS):

        if os.path.exists(f"{LOG_DIR}/{i}/patterns.json"):
            print(f"Patterns for iteration {i} already exist. Skipping LLM generation.")
            patterns = json.load(open(f"{LOG_DIR}/{i}/patterns.json", "r", encoding="utf-8"))
        else:
            patterns = get_context_patterns(
                llm_model=llm_model,
                dataset_name=dataset_name,
                context=context,
                logger=logger,
                temperature=0,
                verbose=True
            )

            _save_patterns(patterns, i)

            patterns_info = search_patterns_in_dataset(patterns["patterns"], df)

            _save_pattern_info(patterns_info, i)

        ###############################
        # Get 'Ground Truth' Patterns #
        ###############################

        with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
            ground_truth_patterns = json.load(f)
        similarities = []

        for pattern in patterns["patterns"]:
            similarities_pattern = []
            for gt_pattern in ground_truth_patterns["patterns"]:
                similarity = compare_patterns(pattern, gt_pattern)
                similarities_pattern.append(similarity)
            similarities.append(similarities_pattern)

        _save_similarity_matrix(similarities, i)

        print("Similarity Matrix:", similarities)

        processed_similarity = process_similarity_matrix(
            similarities,
            ground_truth_patterns["patterns"]
        )

        print("Similarity Summary:", processed_similarity)

        with open(f"{LOG_DIR}/{i}/similarity_summary.json", "w", encoding="utf-8") as f:
            json.dump(processed_similarity, f, indent=4)

def get_average_similarity_dict():
    similarity_summaries = []
    for i in range(N_RUNS):
        with open(
            f"pattern_validation\\{FOLDER_NAME}\\{i}\\similarity_summary.json",
            "r", 
            encoding="utf-8"
        ) as f:
            similarity_summary = json.load(f)
            similarity_summaries.append(similarity_summary)

    average_similarity = {
        "Perfect Matches": 0,
        "Mostly Similar Matches": 0,
        "Partially Similar Matches": 0,
        "Pattern not found": 0,
        "Extra Pattern": 0
    }

    for summary in similarity_summaries:
        for key in average_similarity.keys():
            average_similarity[key] += summary[key]

    for key in average_similarity.keys():
        average_similarity[key] /= len(similarity_summaries)

    return average_similarity

def get_average_occurence_per_category():
    CATEGORIES = [
        "FREQUENT",
        "INFREQUENT"
    ]

    results = {category: [] for category in CATEGORIES}

    for i in range(N_RUNS):
        with open(f"{LOG_DIR}\\{i}\\patterns_info.json", "r", encoding="utf-8") as f:
            patterns_info = json.load(f)
            for pattern in patterns_info:
                category = pattern["occurrence"]
                if category in CATEGORIES:
                    results[category].append(pattern["percentage"])

    average_results = {category: np.mean(percentages) for category, percentages in results.items()}

    return average_results

if __name__ == "__main__":
    # main()
    get_average_similarity = get_average_similarity_dict()
    print("Average Similarity Summary:", get_average_similarity)
    average_occurence = get_average_occurence_per_category()
    print("Average Occurence per Category:", average_occurence)
