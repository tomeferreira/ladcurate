import os
import json
import pandas as pd
import numpy as np
from synthcity.metrics.eval_statistical import WassersteinDistance

from src.curatedata.llm.create_samples import create_samples
from src.curatedata.llm.helpers import search_pattern_helper
from src.curatedata.utils.helpers import load_config
from src.curatedata.loggers.loggers import RunLogger

config = load_config()

N_RUNS = 30

MODELS = [
    "openai/gpt-oss-120b:free",
    # "mistralai/ministral-14b-2512",
    # "deepseek/deepseek-v4-pro",
    # "anthropic/claude-haiku-4.5",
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

def _process_data_similarity_metrics(original_df: pd.DataFrame, generated_df: pd.DataFrame) -> dict:
    """
    Compute similarity metrics between original and generated datasets.
    These include Wasserstein distance for continuous features and Total variation distance for categorical features.
        
    The function returns a dictionary with the computed metrics.
    """
    evaluation_results = {}

    wasserstein_distances = []
    for column in original_df.columns:
        wd = WassersteinDistance().evaluate(original_df[column], generated_df[column])
        wasserstein_distances.append(wd)
    evaluation_results["Wasserstein_Distance"] = np.mean(wasserstein_distances)

    return evaluation_results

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

            for i, pattern in enumerate(ground_truth_patterns["patterns"]):
                print(f"    Ground truth pattern: {pattern}")

                pattern_data = df[search_pattern_helper(pattern, df)]

                for i in range(N_RUNS):
                    run_dir = _run_dir(ds_cfg["log_dir"] / str(i), model_slug, i)

                    # Without statistics
                    generated_data_no_stats = create_samples(
                        llm_model=model,
                        dataset_name=ds_cfg["dataset_name"],
                        pattern=pattern,
                        context=context,
                        report=("Not enough samples found to calculate statistics for pattern. "
                                "You MUST use your domain knowledge and internal statistical "
                                "patterns to synthesize data that is logical and realistic for "
                                "the given pattern"),
                        columns=list(df.columns),
                        num_samples=50,
                        logger=logger,
                        temperature=0,
                        verbose=True,
                    )
                    
                    metrics_no_stats = _process_data_similarity_metrics(pattern_data, generated_data_no_stats)
                    print(f"    Metrics without statistics: {metrics_no_stats}")

                    # With statistics
                    numeric_features = [
                        name for name, info in columns.items() \
                        if info["type"] in ["Continuous Integer", "Continuous Real"]
                    ]
                    stats = {}
                    for feature in pattern_data.columns:
                        if feature in generated_data_no_stats.columns:
                            if feature in [f["name"] for f in numeric_features]:
                                stats[feature] = {
                                    "min": generated_data_no_stats[feature].min(),
                                    "max": generated_data_no_stats[feature].max(),
                                    "mean": generated_data_no_stats[feature].mean(),
                                    "median": generated_data_no_stats[feature].median(),
                                    "std": generated_data_no_stats[feature].std(),
                                    "q25": generated_data_no_stats[feature].quantile(0.25),
                                    "q75": generated_data_no_stats[feature].quantile(0.75),
                                    "null_count": generated_data_no_stats[feature].isna().sum()
                                }
                            else:
                                stats[feature] = {
                                    "categories": generated_data_no_stats[feature].unique().tolist(),
                                    "value_counts": generated_data_no_stats[feature].value_counts().to_dict(),
                                    "null_count": generated_data_no_stats[feature].isna().sum()
                                }
                    report = json.dumps(stats)
                    generate_data_with_stats = create_samples(
                        llm_model=model,
                        dataset_name=ds_cfg["dataset_name"],
                        pattern=pattern,
                        context=context,
                        report=report,
                        columns=list(df.columns),
                        num_samples=50,
                        logger=logger,
                        temperature=0,
                        verbose=True,
                    )

                    metrics_with_stats = _process_data_similarity_metrics(pattern_data, generate_data_with_stats)

                    print(metrics_with_stats)



# ── aggregation helpers ───────────────────────────────────────────────────────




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
            
