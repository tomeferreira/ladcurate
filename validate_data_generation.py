import os
import json
import pandas as pd
import numpy as np
import syntheval

from src.curatedata.llm.create_samples import create_samples
from src.curatedata.llm.helpers import search_pattern_helper
from src.curatedata.utils.helpers import load_config
from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.utils.helpers import get_categorical_features

config = load_config()

N_RUNS = 10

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

    cols_to_drop = []
    for feature, item in pattern.get("features", {}).items():
        if not isinstance(item, dict) and item is not None and not isinstance(item, list):
            cols_to_drop.append(feature)

    if cols_to_drop:
        print(f"    Dropping constant columns: {cols_to_drop}")

    orig_eval = original_df.drop(columns=cols_to_drop)
    gen_eval  = generated_df.drop(columns=cols_to_drop)

    filtered_columns = {k: v for k, v in columns.items() if k not in cols_to_drop}

    categorical_cols = get_categorical_features(orig_eval, dtype=filtered_columns)

    evaluator = syntheval.SynthEval(
        orig_eval,
        cat_cols=categorical_cols,
        verbose=True,
        console='ascii'
    )

    metrics = {
        "h_dist": {},
        "ks_test": {},
        "p_mse": {},
        "cio": {},
    }

    evaluator.evaluate(gen_eval, **metrics)

    raw = evaluator._raw_results

    return {
        "h_dist":             raw["h_dist"]["avg"],
        "h_dist_err":         raw["h_dist"]["err"],
        "ks_avg_dist":        raw["ks_test"]["avg ks"],
        "ks_avg_dist_err":    raw["ks_test"]["ks err"],
        "tvd_avg":            raw["ks_test"]["avg tvd"],
        "tvd_avg_err":        raw["ks_test"]["tvd err"],
        "p_mse":              raw["p_mse"]["avg pMSE"],
        "p_mse_err":          raw["p_mse"]["pMSE err"],
        "cio":                raw["cio"]["avg overlap"],
        "cio_err":            raw["cio"]["overlap err"],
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
                            temperature=1,
                            verbose=True,
                        )

                        _save_dataframe_to_csv(generated_data_no_stats, run_dir, f"generated_data_no_stats_{i}.csv")

                    if os.path.exists(os.path.join(run_dir, f"metrics_no_stats_{i}.json")):
                        with open(os.path.join(run_dir, f"metrics_no_stats_{i}.json"), "r", encoding="utf-8") as f:
                            metrics_no_stats = json.load(f)
                        if metrics_no_stats.get("cio") is not None:
                            pass
                        else:
                            metrics_no_stats = _process_data_similarity_metrics(
                            pattern,
                            pattern_data,
                            generated_data_no_stats,
                            columns=columns,
                            target=ds_cfg["target"]
                        )
                        _save_json(metrics_no_stats, run_dir, f"metrics_no_stats_{i}.json")
                    else:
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
                            temperature=1,
                            verbose=True,
                        )

                        _save_dataframe_to_csv(generate_data_with_stats, run_dir, f"generated_data_with_stats_{i}.csv")

                    if os.path.exists(os.path.join(run_dir, f"metrics_with_stats_{i}.json")):
                        with open(os.path.join(run_dir, f"metrics_with_stats_{i}.json"), "r", encoding="utf-8") as f:
                            metrics_with_stats = json.load(f)
                        if metrics_with_stats.get("cio") is not None:
                            pass
                        else:
                            metrics_with_stats = _process_data_similarity_metrics(
                            pattern,
                            pattern_data,
                            generate_data_with_stats,
                            columns=columns,
                            target=ds_cfg["target"]
                        )
                        _save_json(metrics_with_stats, run_dir, f"metrics_with_stats_{i}.json")
                    else:
                        metrics_with_stats = _process_data_similarity_metrics(
                            pattern,
                            pattern_data,
                            generate_data_with_stats,
                            columns=columns,
                            target=ds_cfg["target"]
                        )
                        _save_json(metrics_with_stats, run_dir, f"metrics_with_stats_{i}.json")



# ── aggregation helpers ───────────────────────────────────────────────────────

def _aggregate_metrics(save: bool = False) -> dict:
    """
    Aggregate metrics across multiple runs for a given model and pattern.
    Returns a dictionary with the mean and standard deviation of each metric.
    """
    aggregated_results = {}
    for model in MODELS:
        model_slug = _sanitize_model_name(model)
        aggregated_results[model_slug] = {}
        for dataset_key, ds_cfg in DATASETS.items():
            all_metrics = []
            for j in range(4):
                for i in range(N_RUNS):
                    for with_stats, label in [(True, "with_stats"), (False, "no_stats")]:
                        run_dir = os.path.join(ds_cfg["log_dir"], model_slug, str(j), str(i))
                        metrics_file = f"metrics_with_stats_{i}.json" if with_stats else f"metrics_no_stats_{i}.json"
                        metrics_path = os.path.join(run_dir, metrics_file)
                        if os.path.exists(metrics_path):
                            with open(metrics_path, "r", encoding="utf-8") as f:
                                all_metrics.append((label, json.load(f)))

            # Aggregate per with_stats/no_stats label
            aggregated_results[model_slug][dataset_key] = {}
            for label in ("with_stats", "no_stats"):
                metrics_list = [m for lbl, m in all_metrics if lbl == label]
                if not metrics_list:
                    continue
                aggregated = {}
                for key in metrics_list[0].keys():
                    values = [m[key] for m in metrics_list if key in m]
                    aggregated[key] = {
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values))
                    }
                aggregated_results[model_slug][dataset_key][label] = aggregated
        aggregated_results[model_slug]["average"] = average_across_datasets(aggregated_results[model_slug])

    if save:
        with open("aggregated_metrics.json", "w", encoding="utf-8") as f:
            json.dump(aggregated_results, f, indent=4)

    return aggregated_results

METRICS = ["h_dist", "ks_avg_dist", "tvd_avg", "p_mse", "cio"]
METRIC_LABELS = {
    "h_dist": "Hellinger",
    "ks_avg_dist": "KS",
    "tvd_avg": "TVD",
    "p_mse": "pMSE",
    "cio": "CIO"
}

def format_cell(data: dict, metric: str) -> str:
    if metric not in data:
        return "---"
    mean = data[metric]["mean"]
    std = data[metric]["std"]
    return f"${mean:.2f} \\pm {std:.2f}$"

def generate_latex_table(aggregated_results: dict) -> str:
    models = list(aggregated_results.keys())
    datasets = list(next(iter(aggregated_results.values())).keys())
    labels = ["with_stats", "no_stats"]

    # Build header
    n_metric_cols = len(METRICS) * len(labels)
    col_spec = "ll" + "c" * n_metric_cols

    header_top = " & & " + " & ".join(
        f"\\multicolumn{{{len(METRICS)}}}{{c}}{{{lbl.replace('_', ' ').title()}}}"
        for lbl in labels
    ) + " \\\\"

    cmidrule = ""
    col = 3
    for _ in labels:
        cmidrule += f"\\cmidrule(lr){{{col}-{col + len(METRICS) - 1}}} "
        col += len(METRICS)

    header_metrics = " & & " + " & ".join(
        METRIC_LABELS[m] for _ in labels for m in METRICS
    ) + " \\\\"

    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\hline",
        header_top,
        cmidrule,
        header_metrics,
        "\\hline",
        "\\hline",
    ]

    for model in models:
        first_row = True
        for dataset in datasets:
            row = []
            if first_row:
                row.append(f"\\multirow{{{len(datasets)}}}{{*}}{{{model}}}")
                first_row = False
            else:
                row.append("")
            row.append(dataset)
            for label in labels:
                data = aggregated_results[model][dataset].get(label, {})
                for metric in METRICS:
                    row.append(format_cell(data, metric))
            lines.append(" & ".join(row) + " \\\\")
        lines.append("\\hline")

    # Replace last \midrule with \bottomrule
    lines[-1] = "\\hline"
    lines += [
        "\\end{tabular}",
        "\\caption{Aggregated metrics per model and dataset}",
        "\\label{tab:aggregated_metrics}",
        "\\end{table}",
    ]

    return "\n".join(lines)

def average_across_datasets(model_data: dict) -> dict:
    """Compute average metrics across all datasets for a given model."""
    labels = ["with_stats", "no_stats"]
    result = {}
    for label in labels:
        result[label] = {}
        for metric in METRICS:
            means = []
            stds = []
            for dataset_data in model_data.values():
                data = dataset_data.get(label, {})
                if metric in data:
                    means.append(data[metric]["mean"])
                    stds.append(data[metric]["std"])
            if means:
                result[label][metric] = {
                    "mean": float(np.mean(means)),
                    "std": float(np.sqrt(np.mean([s**2 for s in stds])))
                }
    return result

if __name__ == "__main__":
    main()

    print("\n\nAggregating metrics across runs...")
    aggregated_results = _aggregate_metrics(save=True)

    print("\n\nGenerating LaTeX table from aggregated_metrics.json...")
    with open("aggregated_metrics.json", "r", encoding="utf-8") as f:
        aggregated_results = json.load(f)
    

    print(aggregated_results)

    generated_table = generate_latex_table(aggregated_results)
    print(generated_table)
