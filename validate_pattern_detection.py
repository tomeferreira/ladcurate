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

MODELS = [
    "openai/gpt-oss-120b:free",
    "mistralai/ministral-14b-2512",
    "deepseek/deepseek-v4-pro",
    "anthropic/claude-haiku-4.5",
]

def _sanitize_model_name(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")

DATASETS = {
    "diabetes": {
        "context_path":    "dataset_context/diabetes.json",
        "dataset_path":    "sim_fed_datasets_diabetes/diabetes_012_health_indicators_BRFSS2015.csv",
        "ground_truth":    "ground_truth/diabetes.json",
        "log_dir":         "pattern_validation/diabetes",
        "dataset_name":    "Diabetes Health Indicators Dataset",
    },
    "titanic": {
        "context_path":    "dataset_context/titanic.json",
        "dataset_path":    "datasets_validation_patterns/titanic.csv",
        "ground_truth":    "ground_truth/titanic.json",
        "log_dir":         "pattern_validation/titanic",
        "dataset_name":    "Titanic Dataset",
    },
    "heart": {
        "context_path":    "dataset_context/heart_disease.json",
        "dataset_path":    "datasets_validation_patterns/heart.csv",
        "ground_truth":    "ground_truth/heart.json",
        "log_dir":         "pattern_validation/heart",
        "dataset_name":    "Heart Disease Dataset",
    },
    "bccoimbra": {
        "context_path":    "dataset_context/bccoimbra.json",
        "dataset_path":    "datasets_validation_patterns/bccoimbra.csv",
        "ground_truth":    "ground_truth/bccoimbra.json",
        "log_dir":         "pattern_validation/bccoimbra",
        "dataset_name":    "BC Coimbra Dataset",
    },
}


# ── helpers ──────────────────────────────────────────────────────────────────

def _run_dir(log_dir: str, model_slug: str, iteration: int) -> str:
    """Return (and create) the directory for one run: log_dir/model/iteration/"""
    path = os.path.join(log_dir, model_slug, str(iteration))
    os.makedirs(path, exist_ok=True)
    return path

def _save_json(data, directory: str, filename: str):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, filename), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def _load_json(directory: str, filename: str):
    with open(os.path.join(directory, filename), "r", encoding="utf-8") as f:
        return json.load(f)

def process_similarity_matrix(similarity_matrix, ground_truth_patterns):
    similarity = {
        "Perfect Matches":          0,
        "Mostly Similar Matches":   0,
        "Partially Similar Matches": 0,
        "Pattern not found":        0,
        "Extra Pattern":            0,
    }
    for i in range(len(ground_truth_patterns)):
        best = max(row[i] for row in similarity_matrix)
        if best == 1:
            similarity["Perfect Matches"] += 1
        elif best >= 0.6:
            similarity["Mostly Similar Matches"] += 1
        elif best >= 0.35:
            similarity["Partially Similar Matches"] += 1
        else:
            similarity["Pattern not found"] += 1

    for row in similarity_matrix:
        if max(row) < 0.35:
            similarity["Extra Pattern"] += 1

    return similarity


# ── main loop ────────────────────────────────────────────────────────────────

def main():
    for dataset_key, ds_cfg in DATASETS.items():
        print(f"\n{'='*60}")
        print(f"DATASET: {dataset_key}")
        print(f"{'='*60}")

        with open(ds_cfg["context_path"], "r", encoding="utf-8") as f:
            info = json.load(f)

        columns = info["Features"]
        context_features = [
            (
                f"{key} -> {col['type']} ({col['description']} {{{col['categories']}}})"
                if col["type"] in ["Categorical", "Binary"]
                else f"{key} -> {col['type']} ({col['description']})"
            )
            for key, col in columns.items()
        ]
        context = {"Context": info["Context"], "Features": context_features}

        df = pd.read_csv(ds_cfg["dataset_path"])
        for col in df.columns:
            if columns[col]["type"] in ["Categorical", "Binary", "Continuous Integer"]:
                if isinstance(df[col].iloc[0], np.floating):
                    df[col] = df[col].astype(int)

        with open(ds_cfg["ground_truth"], "r", encoding="utf-8") as f:
            ground_truth_patterns = json.load(f)

        for model in MODELS:
            model_slug = _sanitize_model_name(model)
            print(f"\n  MODEL: {model}  (slug: {model_slug})")

            logger = RunLogger()
            logger.set_active_dataset(df.to_csv(index=False).encode(), "initial")
            logger.save_dataset_version(df, "initial")

            for i in range(N_RUNS):
                run_dir = _run_dir(ds_cfg["log_dir"], model_slug, i)
                patterns_file = os.path.join(run_dir, "patterns.json")

                # ── Get (or load cached) patterns ──────────────────────
                if os.path.exists(patterns_file):
                    print(f"    [{dataset_key}][{model_slug}] Run {i}: patterns cached, skipping LLM.")
                    patterns = _load_json(run_dir, "patterns.json")
                else:
                    patterns = get_context_patterns(
                        llm_model=model,
                        dataset_name=ds_cfg["dataset_name"],
                        context=context,
                        logger=logger,
                        temperature=0,
                        verbose=True,
                    )
                    _save_json(patterns, run_dir, "patterns.json")

                    patterns_info = search_patterns_in_dataset(patterns["patterns"], df)
                    _save_json(patterns_info, run_dir, "patterns_info.json")

                # ── Compare against ground truth ───────────────────────
                similarities = []
                for pattern in patterns["patterns"]:
                    row = [
                        compare_patterns(pattern, gt_pattern)
                        for gt_pattern in ground_truth_patterns["patterns"]
                    ]
                    similarities.append(row)

                _save_json(similarities, run_dir, "similarity_matrix.json")

                processed = process_similarity_matrix(similarities, ground_truth_patterns["patterns"])
                _save_json(processed, run_dir, "similarity_summary.json")

                print(f"    Run {i} summary: {processed}")


# ── aggregation helpers ───────────────────────────────────────────────────────

def get_average_similarity_dict(dataset_key: str, model: str) -> dict:
    model_slug = _sanitize_model_name(model)
    log_dir = DATASETS[dataset_key]["log_dir"]
    summaries = []
    for i in range(N_RUNS):
        run_dir = os.path.join(log_dir, model_slug, str(i))
        summaries.append(_load_json(run_dir, "similarity_summary.json"))

    keys = summaries[0].keys()
    return {k: sum(s[k] for s in summaries) / len(summaries) for k in keys}


def get_average_occurrence_per_category(dataset_key: str, model: str) -> dict:
    CATEGORIES = ["FREQUENT", "INFREQUENT"]
    model_slug = _sanitize_model_name(model)
    log_dir = DATASETS[dataset_key]["log_dir"]
    results = {cat: [] for cat in CATEGORIES}

    for i in range(N_RUNS):
        run_dir = os.path.join(log_dir, model_slug, str(i))
        patterns_info = _load_json(run_dir, "patterns_info.json")
        for pattern in patterns_info:
            cat = pattern["occurrence"]
            if cat in CATEGORIES:
                results[cat].append(pattern["percentage"])

    return {cat: float(np.mean(vals)) if vals else 0.0 for cat, vals in results.items()}


if __name__ == "__main__":
    while True:
        try:
            main()
            break
        except Exception as e:
            print(f"Error occurred: {e}. Retrying...")

    for dataset_key in DATASETS:
        for model in MODELS:
            model_slug = _sanitize_model_name(model)
            print(f"\n[{dataset_key}] [{model_slug}]")
            avg_sim = get_average_similarity_dict(dataset_key, model)
            print("  Average Similarity Summary:")
            for sim, avg in avg_sim.items():
                print(f"  Average Similarity for {sim}: {round(avg,3)}")
            avg_occ = get_average_occurrence_per_category(dataset_key, model)
            print("  Average Occurrence Summary:")
            for occ, avg in avg_occ.items():
                print(f"  Average Occurrence for {occ}: {round(avg,3)}")
