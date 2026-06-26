import os
import json
import pandas as pd
import numpy as np
import syntheval
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon
from sklearn.preprocessing import LabelEncoder

from src.curatedata.llm.create_samples import create_samples
from src.curatedata.llm.helpers import search_pattern_helper
from src.curatedata.utils.helpers import load_config
from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.utils.helpers import get_categorical_features, get_numeric_features

config = load_config()

N_RUNS = 10

MODELS = [
    # "openai/gpt-oss-120b:free",
    # "mistralai/ministral-14b-2512",
    "deepseek/deepseek-v4-pro",
    # "anthropic/claude-haiku-4.5",
]

def _sanitize_model_name(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")

DATASETS = {
    "diabetes": {
        "context_path":    "dataset_context/diabetes.json",
        "dataset_path":    "sim_fed_datasets_diabetes/diabetes_012_health_indicators_BRFSS2015.csv",
        "ground_truth":    "ground_truth/diabetes.json",
        "log_dir":         "generation_validation/diabetes",
        "dataset_name":    "Diabetes Health Indicators Dataset",
        "target": "Diabetes_012"
    },
    "titanic": {
        "context_path":    "dataset_context/titanic.json",
        "dataset_path":    "datasets_validation_patterns/titanic.csv",
        "ground_truth":    "ground_truth/titanic.json",
        "log_dir":         "generation_validation/titanic",
        "dataset_name":    "Titanic Dataset",
        "target": "Survived"
    },
    "heart": {
        "context_path":    "dataset_context/heart_disease.json",
        "dataset_path":    "datasets_validation_patterns/heart.csv",
        "ground_truth":    "ground_truth/heart.json",
        "log_dir":         "generation_validation/heart",
        "dataset_name":    "Heart Disease Dataset",
        "target": "HeartDisease"
    },
    "bccoimbra": {
        "context_path":    "dataset_context/bccoimbra.json",
        "dataset_path":    "datasets_validation_patterns/bccoimbra.csv",
        "ground_truth":    "ground_truth/bccoimbra.json",
        "log_dir":         "generation_validation/bccoimbra",
        "dataset_name":    "BC Coimbra Dataset",
        "target": "Classification"
    },
}


# ── helpers ──────────────────────────────────────────────────────────────────

def _run_dir(log_dir: str, model_slug: str, iteration: int) -> str:
    """Return (and create) the directory for one run: log_dir/model/iteration/"""
    path = os.path.join(log_dir, model_slug, str(iteration))
    os.makedirs(path, exist_ok=True)
    return path

def _save_dataframe_to_csv(df: pd.DataFrame, directory: str, filename: str):
    os.makedirs(directory, exist_ok=True)
    df.to_csv(os.path.join(directory, filename), index=False)

def _save_json(data, directory: str, filename: str):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, filename), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def _load_json(directory: str, filename: str):
    with open(os.path.join(directory, filename), "r", encoding="utf-8") as f:
        return json.load(f)

def _process_data_similarity_metrics(
        pattern: dict,
        original_df: pd.DataFrame,
        generated_df: pd.DataFrame,
        columns: dict,
        target: str
    ) -> dict:
    """
    Compute similarity metrics between original and generated datasets.
    These include Wasserstein distance for continuous features and Total variation distance for categorical features.
        
    The function returns a dictionary with the computed metrics.
    """

    categorical_cols = get_categorical_features(original_df, dtype=columns)

    evaluator = syntheval.SynthEval(original_df, cat_cols = categorical_cols,
    verbose=True,
    console='ascii')

    metrics = {
        # "corr_diff" : {"mixed_corr": True},
        "h_dist": {},
        "ks_test": {}
    }

    evaluator.evaluate(generated_df, target, **metrics)

    raw = evaluator._raw_results

    return {
        # values
        "h_dist": raw["h_dist"]["avg"],
        "ks_avg_dist": raw["ks_test"]["avg ks"],
        "tvd_avg": raw["ks_test"]["avg tvd"],
        "ks_frac_significant": raw["ks_test"]["frac sigs"],
        # errors
        "h_dist_err": raw["h_dist"]["err"],
        "ks_avg_dist_err": raw["ks_test"]["ks err"],
        "tvd_avg_err": raw["ks_test"]["tvd err"],
    }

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

            for j, pattern in enumerate(ground_truth_patterns["patterns"]):
                run_dir_pattern = _run_dir(ds_cfg["log_dir"], model_slug, j)
                print(f"    Ground truth pattern: {pattern}")

                pattern_data = df[search_pattern_helper(pattern, df)]

                for i in range(N_RUNS):
                    run_dir = os.path.join(run_dir_pattern, str(i))

                    # Without statistics
                    if os.path.exists(os.path.join(run_dir, f"generated_data_no_stats_{i}.csv")):
                        generated_data_no_stats = pd.read_csv(os.path.join(run_dir, f"generated_data_no_stats_{i}.csv"))
                    else:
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
                            num_samples=30,
                            logger=logger,
                            temperature=0,
                            verbose=True,
                        )

                        _save_dataframe_to_csv(generated_data_no_stats, run_dir, f"generated_data_no_stats_{i}.csv")

                    metrics_no_stats = _process_data_similarity_metrics(
                        pattern,
                        pattern_data,
                        generated_data_no_stats,
                        columns=columns,
                        target=ds_cfg["target"]
                    )
                    _save_json(metrics_no_stats, run_dir, f"metrics_no_stats_{i}.json")

                    # With statistics

                    if os.path.exists(os.path.join(run_dir, f"generated_data_with_stats_{i}.csv")):
                        generate_data_with_stats = pd.read_csv(os.path.join(run_dir, f"generated_data_with_stats_{i}.csv"))
                    else:
                        numeric_features = [
                            name for name, info in columns.items() \
                            if info["type"] in ["Continuous Integer", "Continuous Real"]
                        ]
                        numeric_features_set = set(numeric_features)
                        stats = {}
                        for feature in pattern_data.columns:
                            col = pattern_data[feature]
                            
                            if feature in numeric_features_set:
                                stats[feature] = {
                                    "min": float(col.min()),
                                    "max": float(col.max()),
                                    "mean": float(col.mean()),
                                    "median": float(col.median()),
                                    "std": float(col.std()),
                                    "q25": float(col.quantile(0.25)),
                                    "q75": float(col.quantile(0.75)),
                                    "null_count": int(col.isna().sum())
                                }
                            else:
                                v_counts = {str(k): int(v) for k, v in col.value_counts().to_dict().items()}

                                stats[feature] = {
                                    "categories": [x.item() if hasattr(x, 'item') else x for x in col.unique().tolist()],
                                    "value_counts": v_counts,
                                    "null_count": int(col.isna().sum())
                                }
                        report = json.dumps(stats)
                        generate_data_with_stats = create_samples(
                            llm_model=model,
                            dataset_name=ds_cfg["dataset_name"],
                            pattern=pattern,
                            context=context,
                            report=report,
                            columns=list(df.columns),
                            num_samples=30,
                            logger=logger,
                            temperature=0,
                            verbose=True,
                        )

                        _save_dataframe_to_csv(generate_data_with_stats, run_dir, f"generated_data_with_stats_{i}.csv")

                    metrics_with_stats = _process_data_similarity_metrics(
                        pattern,
                        pattern_data,
                        generate_data_with_stats,
                        columns=columns,
                        target=ds_cfg["target"]
                    )
                    _save_json(metrics_with_stats, run_dir, f"metrics_with_stats_{i}.json")



# ── aggregation helpers ───────────────────────────────────────────────────────




if __name__ == "__main__":
    main()

