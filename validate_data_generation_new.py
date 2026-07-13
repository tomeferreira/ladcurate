import os
import json
import concurrent.futures
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import traceback

from src.curatedata.llm.create_samples import create_samples
from src.curatedata.llm.helpers import search_pattern_helper
from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.utils.helpers import get_categorical_features, get_correlation_alerts
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.utils.metrics import calculate_fidelity_metrics, calculate_privacy_metrics

MODELS = [
    "openai/gpt-oss-120b",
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
        "log_dir":         "new_generation_validation/diabetes",
        "dataset_name":    "Diabetes Health Indicators Dataset",
        "target": "Diabetes_012"
    },
    "titanic": {
        "context_path":    "dataset_context/titanic.json",
        "dataset_path":    "datasets_validation_patterns/titanic.csv",
        "ground_truth":    "ground_truth/titanic.json",
        "log_dir":         "new_generation_validation/titanic",
        "dataset_name":    "Titanic Dataset",
        "target": "Survived"
    },
    "heart": {
        "context_path":    "dataset_context/heart_disease.json",
        "dataset_path":    "datasets_validation_patterns/heart.csv",
        "ground_truth":    "ground_truth/heart.json",
        "log_dir":         "new_generation_validation/heart",
        "dataset_name":    "Heart Disease Dataset",
        "target": "HeartDisease"
    },
    "bccoimbra": {
        "context_path":    "dataset_context/bccoimbra.json",
        "dataset_path":    "datasets_validation_patterns/bccoimbra.csv",
        "ground_truth":    "ground_truth/bccoimbra.json",
        "log_dir":         "new_generation_validation/bccoimbra",
        "dataset_name":    "BC Coimbra Dataset",
        "target": "Classification"
    },
}
MODEL_FACTORY = {
    "XGBoost": lambda: XGBClassifier(),
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Random Forest": lambda: RandomForestClassifier(),
}

# ── helpers ──────────────────────────────────────────────────────────────────

def _run_dir(log_dir: str, model_slug: str) -> str:
    """Return (and create) the directory for one run: log_dir/model/"""
    path = os.path.join(log_dir, model_slug)
    os.makedirs(path, exist_ok=True)
    return path

def _save_dataframe_to_csv(df: pd.DataFrame, directory: str, filename: str):
    os.makedirs(directory, exist_ok=True)
    df.to_csv(os.path.join(directory, filename), index=False)

def _save_json(data, directory: str, filename: str):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, filename), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def _generate_pattern_samples(
    run_dir: str,
    filename: str,
    llm_model: str,
    dataset_name: str,
    context: dict,
    pattern: dict,
    report: str,
    columns: list,
    data_to_gen: int,
    logger: RunLogger,
    temperature: float = 1,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Generate (or load from cache) samples for a single pattern/class,
    looping in batches of up to 50 until data_to_gen is reached.
    """
    filepath = os.path.join(run_dir, filename)

    if os.path.exists(filepath):
        return pd.read_csv(filepath)

    print(f"Generating {data_to_gen} samples for pattern: {pattern}")

    generated_data = None
    generated_samples = 0

    create_samples_kwargs = dict(
        llm_model=llm_model,
        dataset_name=dataset_name,
        context=context,
        pattern=pattern,
        report=report,
        columns=columns,
        logger=logger,
        verbose=verbose,
    )
    if temperature is not None:
        create_samples_kwargs["temperature"] = temperature

    while generated_data is None or generated_samples < data_to_gen:
        batch = create_samples(
            **create_samples_kwargs,
            num_samples=min(50, data_to_gen - generated_samples),
        )
        generated_samples += len(batch)
        generated_data = (
            pd.concat([generated_data, batch], ignore_index=True)
            if generated_data is not None
            else batch
        )
        print(f"Generated {generated_samples}/{data_to_gen} samples for pattern: {pattern}")

    _save_dataframe_to_csv(generated_data, run_dir, filename)
    return generated_data

def _build_preprocessor(
    train_x: pd.DataFrame,
    categorical_features: list,
    numeric_features: list,
) -> ColumnTransformer:
    """
    Build and fit a preprocessor on the real training data only.
    - Categorical features: one-hot encoded, unseen categories ignored.
    - Numeric features: min-max scaled to [0, 1] based on real train range.
      Values outside this range (e.g. from generated data) will fall
      outside [0, 1] after transform — this is expected and worth logging.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ("num", MinMaxScaler(), numeric_features),
        ],
        remainder="passthrough",
    )
    preprocessor.fit(train_x)
    return preprocessor

def _compute_classifier_metrics(
    train_x: np.ndarray,
    train_y_enc: np.ndarray,
    test_x: np.ndarray,
    test_y_enc: np.ndarray,
    is_binary: bool,
) -> dict:
    """Train each classifier on (train_x, train_y_enc) and evaluate on (test_x, test_y_enc)."""
    metrics = {}

    for model_name, build_model in MODEL_FACTORY.items():
        model = build_model()
        model.fit(train_x, train_y_enc)

        preds = model.predict(test_x)
        proba = model.predict_proba(test_x)

        roc_auc = (
            roc_auc_score(test_y_enc, proba[:, 1])
            if is_binary
            else roc_auc_score(test_y_enc, proba, multi_class="ovr", average="weighted")
        )

        metrics[model_name] = {
            "accuracy": accuracy_score(test_y_enc, preds),
            "f1_score": f1_score(test_y_enc, preds, average="binary" if is_binary else "weighted"),
            "roc_auc": roc_auc,
        }

    return metrics

def _fit_fold_preprocessing(
    train_x: pd.DataFrame,
    train_y: pd.Series,
) -> dict:
    """
    Fit preprocessor and label encoder ONCE per fold, on real training data only.
    Shared by every model/mode evaluated within this fold.
    """
    categorical_features = get_categorical_features(train_x)
    numeric_features = [col for col in train_x.columns if col not in categorical_features]

    preprocessor = _build_preprocessor(train_x, categorical_features, numeric_features)
    label_encoder = LabelEncoder().fit(train_y)

    return {
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "is_binary": len(label_encoder.classes_) == 2,
    }

def _train_real_baseline(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    test_x: pd.DataFrame,
    test_y: pd.Series,
    fold_preprocessing: dict,
) -> dict:
    """
    TRTR metrics — trained on real data, evaluated on real test data.
    Computed ONCE per fold; identical for every model, so callers should
    reuse this result instead of recomputing it per model.
    """
    preprocessor = fold_preprocessing["preprocessor"]
    label_encoder = fold_preprocessing["label_encoder"]

    train_x_enc = preprocessor.transform(train_x)
    test_x_enc = preprocessor.transform(test_x)
    train_y_enc = label_encoder.transform(train_y)
    test_y_enc = label_encoder.transform(test_y)

    return _compute_classifier_metrics(
        train_x_enc, train_y_enc, test_x_enc, test_y_enc, fold_preprocessing["is_binary"]
    )

def _evaluate_synthetic_data(
    generated_data: pd.DataFrame,
    test_x: pd.DataFrame,
    test_y: pd.Series,
    target_column: str,
    fold_preprocessing: dict,
) -> dict:
    """
    TSTR metrics — trained on synthetic data, evaluated on the SAME real
    test set and using the SAME preprocessor/label encoder as the real
    baseline for this fold. Called once per model/mode.
    """
    preprocessor = fold_preprocessing["preprocessor"]
    label_encoder = fold_preprocessing["label_encoder"]

    generated_x = generated_data.drop(columns=[target_column])
    generated_y = generated_data[target_column]

    generated_x_enc = preprocessor.transform(generated_x)
    test_x_enc = preprocessor.transform(test_x)
    generated_y_enc = label_encoder.transform(generated_y)
    test_y_enc = label_encoder.transform(test_y)

    return _compute_classifier_metrics(
        generated_x_enc, generated_y_enc, test_x_enc, test_y_enc, fold_preprocessing["is_binary"]
    )

def _get_metrics_for_generated_data(
    generated_data: pd.DataFrame,
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    test_y: pd.Series,
    target_column: str,
    fold_preprocessing: dict,
    real_baseline_metrics: dict,
    fidelity_metrics: dict,
    privacy_metrics: dict
) -> dict:
    """
    Metrics for one model's generated data, reusing the fold-level
    preprocessor and the already-computed real baseline (TRTR) —
    only the TSTR part is computed here.
    """
    synthetic_metrics = _evaluate_synthetic_data(
        generated_data=generated_data,
        test_x=test_x,
        test_y=test_y,
        target_column=target_column,
        fold_preprocessing=fold_preprocessing,
    )

    return {
        "performance_metrics": {
            "train_test_metrics": real_baseline_metrics,
            "synthetic_test_metrics": synthetic_metrics,
        },
        "fidelity_metrics": {
            "synthetic_vs_real": fidelity_metrics,
        },
        "privacy_metrics": {
            "synthetic_vs_real": privacy_metrics,
        },
    }

def _compute_pattern_fidelity_privacy(
    pattern_train_x: pd.DataFrame,
    pattern_generated_x: pd.DataFrame,
    categorical_cols: list,
    columns_without_target: dict,
) -> tuple[dict, dict]:
    """
    Fidelity/privacy for ONE pattern only: compares generated rows for this
    pattern against the real rows that match this same pattern.
    """
    fidelity = calculate_fidelity_metrics(
        df_train=pattern_train_x,
        df_generated=pattern_generated_x,
        categorical_cols=categorical_cols,
        columns=columns_without_target,
    )
    privacy = calculate_privacy_metrics(
        df_train=pattern_train_x,
        df_generated=pattern_generated_x,
        columns=columns_without_target,
    )
    return fidelity, privacy

def _average_metrics(metrics_list: list[dict]) -> dict:
    """Average a list of same-shaped nested numeric metric dicts."""
    metrics_list = [m for m in metrics_list if m]
    if not metrics_list:
        return {}
    flat = pd.json_normalize(metrics_list)
    avg = flat.mean(numeric_only=True, skipna=True).to_dict()

    result: dict = {}
    for flat_key, value in avg.items():
        keys = flat_key.split(".")
        d = result
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
    return result

def _run_model_for_fold(
    model_name, dataset_name, i, x_train, y_train, x_test, y_test,
    train_dataset, context, columns, fold_preprocessing,
    real_baseline_metrics, logger,
):
    model_slug = _sanitize_model_name(model_name)
    run_dir_pattern = _run_dir(DATASETS[dataset_name]["log_dir"], model_slug)
    run_dir = os.path.join(run_dir_pattern, f"fold_{i + 1}")
    os.makedirs(run_dir, exist_ok=True)

    print(f"Fold {i + 1} — model {model_name} — dataset {dataset_name}")

    target_column = DATASETS[dataset_name]["target"]
    columns_without_target = {c: t for c, t in columns.items() if c != target_column}

    generated_data_no_stats = None
    generated_data_with_stats = None

    pattern_fidelity_no_stats, pattern_privacy_no_stats = [], []
    pattern_fidelity_with_stats, pattern_privacy_with_stats = [], []

    for j, y_class in enumerate(np.unique(y_train)):
        pattern = {
            "features": {DATASETS[dataset_name]["target"]: y_class},
            "occurrence": "FREQUENT",
        }
        pattern_data = train_dataset[search_pattern_helper(pattern=pattern, dataset=train_dataset)]
        data_to_gen = len(train_dataset) // len(np.unique(y_train))

        generated_data_no_stats_j = _generate_pattern_samples(
            run_dir=run_dir, filename=f"generated_data_no_stats_{j}.csv",
            llm_model=model_name, dataset_name=DATASETS[dataset_name]["dataset_name"],
            context=context, pattern=pattern,
            report=("Not enough samples found to calculate statistics for pattern. "
                    "You MUST use your domain knowledge and internal statistical "
                    "patterns to synthesize data that is logical and realistic for "
                    "the given pattern"),
            columns=list(pattern_data.columns), data_to_gen=data_to_gen,
            logger=logger, temperature=1, verbose=True,
        )
        generated_data_no_stats = (
            pd.concat([generated_data_no_stats, generated_data_no_stats_j], ignore_index=True)
            if generated_data_no_stats is not None else generated_data_no_stats_j
        )

        stats_path = os.path.join(run_dir, f"generated_data_with_stats_{j}.csv")
        if os.path.exists(stats_path):
            df = pd.read_csv(stats_path)
        else:
            numeric_features = [
                name for name, info in columns.items()
                if info["type"] in ["Continuous Integer", "Continuous Real"]
            ]
            ydata_report, _ = get_ydataprofiling_report_summary(
                df=pattern_data,
                schema={
                    key: "categorical" if col["type"] in ["Categorical", "Binary"]
                    else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                    else "unsupported"
                    for key, col in columns.items()
                },
                sensitive=True
            )
            numeric_features_set = set(numeric_features)
            stats = {}
            for feature in pattern_data.columns:
                col = pattern_data[feature]
                if feature in numeric_features_set:
                    stats[feature] = {
                        "min": float(col.min()), "max": float(col.max()),
                        "mean": float(col.mean()), "median": float(col.median()),
                        "std": float(col.std()), "q25": float(col.quantile(0.25)),
                        "q75": float(col.quantile(0.75)),
                        "skew": float(col.skew()) if not pd.isna(col.skew()) else None,
                        "null_count": int(col.isna().sum())
                    }
                else:
                    non_null = col.dropna()
                    v_counts_pct = {
                        str(k): round(float(v) / len(non_null) * 100, 1)
                        for k, v in non_null.value_counts().to_dict().items()
                    }
                    stats[feature] = {
                        "categories": [x.item() if hasattr(x, 'item') else x for x in col.unique().tolist()],
                        "value_counts_pct": v_counts_pct,
                        "null_count": int(col.isna().sum())
                    }
            correlation_matrix = ydata_report.get_description().correlations["auto"]
            stats["correlation_alerts"] = get_correlation_alerts(correlation_matrix, threshold=0.5)

            df = _generate_pattern_samples(
                run_dir=run_dir, filename=f"generated_data_with_stats_{j}.csv",
                llm_model=model_name, dataset_name=DATASETS[dataset_name]["dataset_name"],
                context=context, pattern=pattern, report=json.dumps(stats),
                columns=list(pattern_data.columns), data_to_gen=data_to_gen,
                logger=logger, temperature=1, verbose=True,
            )
        generated_data_with_stats = (
            pd.concat([generated_data_with_stats, df], ignore_index=True)
            if generated_data_with_stats is not None else df
        )

        # --- per-pattern fidelity/privacy ---
        cat_cols = get_categorical_features(pattern_data.drop(columns=[target_column]))

        fid_ns, priv_ns = _compute_pattern_fidelity_privacy(
            pattern_train_x=pattern_data.drop(columns=[target_column]),
            pattern_generated_x=generated_data_no_stats_j.drop(columns=[target_column]),
            categorical_cols=cat_cols,
            columns_without_target=columns_without_target,
        )
        pattern_fidelity_no_stats.append(fid_ns)
        pattern_privacy_no_stats.append(priv_ns)
        _save_json(fid_ns, run_dir, f"fidelity_no_stats_{j}.json")
        _save_json(priv_ns, run_dir, f"privacy_no_stats_{j}.json")

        fid_ws, priv_ws = _compute_pattern_fidelity_privacy(
            pattern_train_x=pattern_data.drop(columns=[target_column]),
            pattern_generated_x=generated_data_with_stats.drop(columns=[target_column]),
            categorical_cols=cat_cols,
            columns_without_target=columns_without_target,
        )
        pattern_fidelity_with_stats.append(fid_ws)
        pattern_privacy_with_stats.append(priv_ws)
        _save_json(fid_ws, run_dir, f"fidelity_with_stats_{j}.json")
        _save_json(priv_ws, run_dir, f"privacy_with_stats_{j}.json")

    # average fidelity/privacy across patterns
    fidelity_no_stats = _average_metrics(pattern_fidelity_no_stats)
    privacy_no_stats = _average_metrics(pattern_privacy_no_stats)
    fidelity_with_stats = _average_metrics(pattern_fidelity_with_stats)
    privacy_with_stats = _average_metrics(pattern_privacy_with_stats)

    metrics_no_stats = _get_metrics_for_generated_data(
        generated_data=generated_data_no_stats, train_x=x_train, test_x=x_test,
        test_y=y_test, target_column=DATASETS[dataset_name]["target"],
        fold_preprocessing=fold_preprocessing, real_baseline_metrics=real_baseline_metrics,
        fidelity_metrics=fidelity_no_stats, privacy_metrics=privacy_no_stats,
    )
    _save_json(metrics_no_stats, run_dir, f"metrics_no_stats_{i}.json")

    metrics_with_stats = _get_metrics_for_generated_data(
        generated_data=generated_data_with_stats, train_x=x_train, test_x=x_test,
        test_y=y_test, target_column=DATASETS[dataset_name]["target"],
        fold_preprocessing=fold_preprocessing, real_baseline_metrics=real_baseline_metrics,
        fidelity_metrics=fidelity_with_stats, privacy_metrics=privacy_with_stats,
    )
    _save_json(metrics_with_stats, run_dir, f"metrics_with_stats_{i}.json")

    return model_name, metrics_no_stats, metrics_with_stats

# ── main loop ────────────────────────────────────────────────────────────────

def validate_data_generation(dataset_name: str, n_splits: int = 10) -> None:
    """
    Validate the data generation process for a given dataset, across all
    configured LLM models. Folds are computed once and shared identically
    by every model.
    """

    with open(DATASETS[dataset_name]["context_path"], "r", encoding="utf-8") as f:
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

    # 1. Read Dataset — done ONCE for the whole dataset, shared across models/folds
    dataset = pd.read_csv(DATASETS[dataset_name]["dataset_path"])
    for col in dataset.columns:
        if columns[col]["type"] in ["Categorical", "Binary", "Continuous Integer"]:
            if isinstance(dataset[col].iloc[0], np.floating):
                dataset[col] = dataset[col].astype(int)

    x = dataset.drop(columns=[DATASETS[dataset_name]["target"]])
    y = dataset[DATASETS[dataset_name]["target"]]

    logger = RunLogger()
    logger.set_active_dataset(dataset.to_csv(index=False).encode(), "initial")
    logger.save_dataset_version(dataset, "initial")

    # 2. Stratified K-Fold Cross-Validation

    skf = StratifiedKFold(n_splits=n_splits)
    splits = list(skf.split(x, y))

    for i, (train_index, test_index) in enumerate(splits):
        print(f"Fold {i + 1}/{n_splits}")

        x_test = x.iloc[test_index].reset_index(drop=True)
        y_test = y.iloc[test_index].reset_index(drop=True)
        x_train = x.iloc[train_index].reset_index(drop=True)
        y_train = y.iloc[train_index].reset_index(drop=True)

        train_dataset = pd.concat([x_train, y_train], axis=1)

         # 3. Gerar dados para TODOS os modelos primeiro
        fold_preprocessing = _fit_fold_preprocessing(x_train, y_train)
        real_baseline_metrics = _train_real_baseline(
            x_train, y_train, x_test, y_test, fold_preprocessing
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = {
                executor.submit(
                    _run_model_for_fold, model_name, dataset_name, i, x_train, y_train,
                    x_test, y_test, train_dataset, context, columns, fold_preprocessing,
                    real_baseline_metrics, logger,
                ): model_name
                for model_name in MODELS
            }
            for future in concurrent.futures.as_completed(futures):
                model_name = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"Model {model_name} failed on fold {i + 1}: {e}")
                    traceback.print_exc()

    return

def get_metric_means(model_name: str, dataset_name: str, n_splits: int = 10, verbose: bool = False) -> dict:
    """
    Compute the mean metrics across all folds for a given model and dataset.
    """
    model_slug = _sanitize_model_name(model_name)
    run_dir_pattern = _run_dir(DATASETS[dataset_name]["log_dir"], model_slug)

    metrics_no_stats_list = []
    metrics_with_stats_list = []

    for i in range(n_splits):
        fold_dir = os.path.join(run_dir_pattern, f"fold_{i + 1}")
        metrics_no_stats_path = os.path.join(fold_dir, f"metrics_no_stats_{i}.json")
        metrics_with_stats_path = os.path.join(fold_dir, f"metrics_with_stats_{i}.json")

        if os.path.exists(metrics_no_stats_path):
            with open(metrics_no_stats_path, "r", encoding="utf-8") as f:
                metrics_no_stats_list.append(json.load(f))

        if os.path.exists(metrics_with_stats_path):
            with open(metrics_with_stats_path, "r", encoding="utf-8") as f:
                metrics_with_stats_list.append(json.load(f))

    def compute_mean_performance_metrics(performance_metrics_list):
        CLASSIFIERS = ["XGBoost", "Logistic Regression", "Random Forest"]
        METRICS = ["accuracy", "f1_score", "roc_auc"]
        performance_metrics = {}
        performance_metrics["baseline"] = {}
        performance_metrics["synthetic"] = {}

        for classifier in CLASSIFIERS:
            performance_metrics["baseline"][classifier] = {}
            performance_metrics["synthetic"][classifier] = {}
            for metric in METRICS:
                baseline_values = [
                    fold_metrics["train_test_metrics"][classifier][metric]
                    for fold_metrics in performance_metrics_list if fold_metrics["train_test_metrics"][classifier][metric] is not None
                ]
                performance_metrics["baseline"][classifier][metric] = {}
                performance_metrics["baseline"][classifier][metric]["mean"] = np.mean(baseline_values)
                performance_metrics["baseline"][classifier][metric]["std"] = np.std(baseline_values)
                synthetic_values = [
                    fold_metrics["synthetic_test_metrics"][classifier][metric]
                    for fold_metrics in performance_metrics_list if fold_metrics["synthetic_test_metrics"][classifier][metric] is not None
                ]
                performance_metrics["synthetic"][classifier][metric] = {}
                performance_metrics["synthetic"][classifier][metric]["mean"] = np.mean(synthetic_values)
                performance_metrics["synthetic"][classifier][metric]["std"] = np.std(synthetic_values)

        return performance_metrics
    
    def compute_mean_fidelity_metrics(fidelity_metrics_list):
        METRICS = ["ks", "tv_complement", "correlation_similarity", "contingency_similarity", "range_coverage", "statistic_similarity"]

        fidelity_metrics = {}
        for metric in METRICS:
            values = [
                fold_metrics["synthetic_vs_real"][metric]["mean"]
                for fold_metrics in fidelity_metrics_list if fold_metrics["synthetic_vs_real"][metric]["mean"] is not None
            ]
            fidelity_metrics[metric] = {}
            fidelity_metrics[metric]["mean"] = np.mean(values)
            fidelity_metrics[metric]["std"] = np.std(values)

        return fidelity_metrics

    def compute_mean_privacy_metrics(privacy_metrics_list):
        METRICS = ["novelty_score"]

        privacy_metrics = {}
        for metric in METRICS:
            values = [
                fold_metrics["synthetic_vs_real"][metric]
                for fold_metrics in privacy_metrics_list if fold_metrics["synthetic_vs_real"][metric] is not None
            ]
            privacy_metrics[metric] = {}
            privacy_metrics[metric]["mean"] = np.mean(values)
            privacy_metrics[metric]["std"] = np.std(values)

        return privacy_metrics

    def compute_mean_metrics(metrics_list):
        
        performance_metrics = compute_mean_performance_metrics([m["performance_metrics"] for m in metrics_list])
        fidelity_metrics = compute_mean_fidelity_metrics([m["fidelity_metrics"] for m in metrics_list])
        privacy_metrics = compute_mean_privacy_metrics([m["privacy_metrics"] for m in metrics_list])

        return {
            "performance_metrics": performance_metrics,
            "fidelity_metrics": fidelity_metrics,
            "privacy_metrics": privacy_metrics,
        }

    mean_metrics_no_stats = compute_mean_metrics(metrics_no_stats_list)
    mean_metrics_with_stats = compute_mean_metrics(metrics_with_stats_list)

    if verbose:
        print(f"\n\nMean metrics for model: {model_name}, dataset: {dataset_name}")

        print("Performance Metrics:")
        print("Mean metrics without stats:")
        print("Baseline Metrics:")
        for classifier, metrics in mean_metrics_no_stats["performance_metrics"]["baseline"].items():
            print(f"{classifier}:")
            for metric, metric_value in metrics.items():
                print(f"  {metric}: {round(metric_value["mean"],3)} +- {round(metric_value["std"],3)}")
        print("Synthetic Metrics:")
        for classifier, metrics in mean_metrics_no_stats["performance_metrics"]["synthetic"].items():
            print(f"{classifier}:")
            for metric, metric_value in metrics.items():
                print(f"  {metric}: {round(metric_value,3)} +- {round(metric_value,3)}")
        print("Mean metrics with stats:")
        print("Synthetic Metrics:")
        for classifier, metrics in mean_metrics_with_stats["performance_metrics"]["synthetic"].items():
            print(f"{classifier}:")
            for metric, metric_value in metrics.items():
                print(f"  {metric}: {round(metric_value,3)} +- {round(metric_value,3)}")

        print("Fiedlity Metrics:")
        print("Mean metrics without stats:")
        for key, value in mean_metrics_no_stats["fidelity_metrics"].items():
            print(f"{key}: {round(value,3)} +- {round(value,3)}")
        print("Mean metrics with stats:")
        for key, value in mean_metrics_with_stats["fidelity_metrics"].items():
            print(f"{key}: {round(value,3)} +- {round(value,3)}")
        
        print("Privacy Metrics:")
        print("Mean metrics without stats:")
        for key, value in mean_metrics_no_stats["privacy_metrics"].items():
            print(f"{key}: {round(value,3)} +- {round(value,3)}")
        print("Mean metrics with stats:")
        for key, value in mean_metrics_with_stats["privacy_metrics"].items():
            print(f"{key}: {round(value,3)} +- {round(value,3)}")

    return {
        "mean_metrics_no_stats": mean_metrics_no_stats,
        "mean_metrics_with_stats": mean_metrics_with_stats,
    }

def get_overall_mean_metrics(metric_data: dict, verbose: bool = True) -> dict:

    """
    Compute the overall mean metrics across all datasets for a model.
    """

    metric_results = {}
    metric_results["mean_metrics_no_stats"] = {}
    metric_results["mean_metrics_with_stats"] = {}
    metric_results["mean_metrics_no_stats"]["performance_metrics"] = {}
    metric_results["mean_metrics_with_stats"]["performance_metrics"] = {}
    metric_results["mean_metrics_no_stats"]["fidelity_metrics"] = {}
    metric_results["mean_metrics_with_stats"]["fidelity_metrics"] = {}
    metric_results["mean_metrics_no_stats"]["privacy_metrics"] = {}
    metric_results["mean_metrics_with_stats"]["privacy_metrics"] = {}

    def _compute_overall_mean_performance_metrics(metric_data: dict, metric_key: str) -> dict:
        CLASSIFIERS = ["XGBoost", "Logistic Regression", "Random Forest"]
        METRICS = ["accuracy", "f1_score", "roc_auc"]
        overall_performance_metrics = {}
        overall_performance_metrics["baseline"] = {}
        overall_performance_metrics["synthetic"] = {}

        for classifier in CLASSIFIERS:
            overall_performance_metrics["baseline"][classifier] = {}
            overall_performance_metrics["synthetic"][classifier] = {}
            for metric in METRICS:
                baseline_values = [
                    dataset_metrics[metric_key]["performance_metrics"]["baseline"][classifier][metric]["mean"]
                    for dataset_metrics in metric_data.values() if dataset_metrics[metric_key]["performance_metrics"]["baseline"][classifier][metric]["mean"] is not None
                ]
                overall_performance_metrics["baseline"][classifier][metric] = {
                    "mean": np.mean(baseline_values),
                    "std": np.std(baseline_values),
                }
                synthetic_values = [
                    dataset_metrics[metric_key]["performance_metrics"]["synthetic"][classifier][metric]["mean"]
                    for dataset_metrics in metric_data.values() if dataset_metrics[metric_key]["performance_metrics"]["synthetic"][classifier][metric]["mean"] is not None
                ]
                overall_performance_metrics["synthetic"][classifier][metric] = {
                    "mean": np.mean(synthetic_values),
                    "std": np.std(synthetic_values),
                }

        return overall_performance_metrics

    def _compute_overall_mean_fidelity_metrics(metric_data: dict, metric_key: str) -> dict:
        METRICS = ["ks", "tv_complement", "correlation_similarity", "contingency_similarity", "range_coverage", "statistic_similarity"]
        overall_fidelity_metrics = {}

        for metric in METRICS:
            values = [
                dataset_metrics[metric_key]["fidelity_metrics"][metric]["mean"]
                for dataset_metrics in metric_data.values() if dataset_metrics[metric_key]["fidelity_metrics"][metric]["mean"] is not None and not np.isnan(dataset_metrics[metric_key]["fidelity_metrics"][metric]["mean"]) and dataset_metrics[metric_key]["fidelity_metrics"][metric]["mean"] != 0
            ]
            overall_fidelity_metrics[metric] = {
                "mean": np.mean(values),
                "std": np.std(values),
            }

        return overall_fidelity_metrics

    def _compute_overall_mean_privacy_metrics(metric_data: dict, metric_key: str) -> dict:
        METRICS = ["novelty_score"]
        overall_privacy_metrics = {}

        for metric in METRICS:
            values = [
                dataset_metrics[metric_key]["privacy_metrics"][metric]["mean"]
                for dataset_metrics in metric_data.values() if dataset_metrics[metric_key]["privacy_metrics"][metric]["mean"] is not None and not np.isnan(dataset_metrics[metric_key]["privacy_metrics"][metric]["mean"]) and dataset_metrics[metric_key]["privacy_metrics"][metric]["mean"] != 0
            ]
            overall_privacy_metrics[metric] = {
                "mean": np.mean(values),
                "std": np.std(values),
            }

        return overall_privacy_metrics

    metric_results["mean_metrics_no_stats"]["performance_metrics"] = _compute_overall_mean_performance_metrics(metric_data, "mean_metrics_no_stats")
    metric_results["mean_metrics_with_stats"]["performance_metrics"] = _compute_overall_mean_performance_metrics(metric_data, "mean_metrics_with_stats")
    metric_results["mean_metrics_no_stats"]["fidelity_metrics"] = _compute_overall_mean_fidelity_metrics(metric_data, "mean_metrics_no_stats")
    metric_results["mean_metrics_with_stats"]["fidelity_metrics"] = _compute_overall_mean_fidelity_metrics(metric_data, "mean_metrics_with_stats")
    metric_results["mean_metrics_no_stats"]["privacy_metrics"] = _compute_overall_mean_privacy_metrics(metric_data, "mean_metrics_no_stats")
    metric_results["mean_metrics_with_stats"]["privacy_metrics"] = _compute_overall_mean_privacy_metrics(metric_data, "mean_metrics_with_stats")

    return metric_results

def _print_performance_table(metric_results: dict) -> None:
    print(r"% Performance Metrics Table (requires \usepackage{multirow} in your preamble)")
    print(r"\begin{table}[ht]")
    print(r"\centering")
    print(r"\scriptsize")
    print(r"\caption{Performance metrics across all models and datasets: baseline vs.\ synthetic (with stats / no stats).}")
    print(r"\label{tab:performance_metrics}")
    print(r"\begin{tabular}{|>{\centering\arraybackslash}m{1.8cm}|>{\centering\arraybackslash}m{1.6cm}|>{\centering\arraybackslash}m{1.8cm}|>{\centering\arraybackslash}m{1.4cm}|>{\centering\arraybackslash}m{1.8cm}|>{\centering\arraybackslash}m{1.8cm}|>{\centering\arraybackslash}m{1.8cm}|}")
    print(r"\hline")
    print(
        r"Model & Dataset & Classifier & Metric & Baseline & "
        r"Synthetic (With Stats) & Synthetic (No Stats) \\"
    )
    print(r"\hline")

    for model, datasets in metric_results.items():
        # Total rows this model spans = sum over datasets of (n_classifiers * n_metrics)
        model_row_count = 0
        for dataset, metric_means in datasets.items():
            perf_no = metric_means["mean_metrics_no_stats"]["performance_metrics"]
            n_classifiers = len(perf_no["baseline"])
            n_metrics = len(next(iter(perf_no["baseline"].values())))
            model_row_count += n_classifiers * n_metrics

        model_first_row = True

        for dataset, metric_means in datasets.items():
            perf_no = metric_means["mean_metrics_no_stats"]["performance_metrics"]
            perf_with = metric_means["mean_metrics_with_stats"]["performance_metrics"]

            classifiers = list(perf_no["baseline"].keys())
            metrics = list(next(iter(perf_no["baseline"].values())).keys())
            dataset_row_count = len(classifiers) * len(metrics)
            dataset_first_row = True

            for classifier in classifiers:
                for i, metric in enumerate(metrics):
                    baseline_val = perf_no["baseline"][classifier][metric]
                    synth_with_val = perf_with["synthetic"][classifier][metric]
                    synth_no_val = perf_no["synthetic"][classifier][metric]

                    model_cell = (
                        r"\multirow{" + str(model_row_count) + "}{*}{" + model + "}"
                        if model_first_row else ""
                    )
                    dataset_cell = (
                        r"\multirow{" + str(dataset_row_count) + "}{*}{" + dataset + "}"
                        if dataset_first_row else ""
                    )
                    classifier_cell = classifier if i == 0 else ""

                    print(
                        f"{model_cell} & {dataset_cell} & {classifier_cell} & {metric} & "
                        f"${baseline_val["mean"]:.3f}\\pm{baseline_val["std"]:.3f}$ & ${synth_with_val["mean"]:.3f}\\pm{synth_with_val["std"]:.3f}$ & ${synth_no_val["mean"]:.3f}\\pm{synth_no_val["std"]:.3f}$ \\\\"
                    )

                    model_first_row = False
                    dataset_first_row = False
            print(r"\cline{2-7}")
        print(r"\hline")

    print(r"\end{tabular}")
    print(r"\end{table}")
    print()

def _print_fidelity_or_privacy_table(metric_results: dict, metric_key: str, caption: str, label: str) -> None:
    print(r"% " + caption + r" Table (requires \usepackage{multirow} in your preamble)")
    print(r"\begin{table}[ht]")
    print(r"\centering")
    print(r"\scriptsize")
    print(r"\caption{" + caption + r": no stats vs.\ with stats, across all models and datasets.}")
    print(r"\label{tab:" + label + "}")
    print(r"\begin{tabular}{lllcc}")
    print(r"\hline")
    print(r"Model & Dataset & Metric & No Stats & With Stats \\")
    print(r"\hline")

    for model, datasets in metric_results.items():
        model_row_count = 0
        for dataset, metric_means in datasets.items():
            model_row_count += len(metric_means["mean_metrics_no_stats"][metric_key])

        model_first_row = True

        for dataset, metric_means in datasets.items():
            values_no = metric_means["mean_metrics_no_stats"][metric_key]
            values_with = metric_means["mean_metrics_with_stats"][metric_key]

            dataset_row_count = len(values_no)
            dataset_first_row = True

            for metric in values_no.keys():
                model_cell = (
                    r"\multirow{" + str(model_row_count) + "}{*}{" + model + "}"
                    if model_first_row else ""
                )
                dataset_cell = (
                    r"\multirow{" + str(dataset_row_count) + "}{*}{" + dataset + "}"
                    if dataset_first_row else ""
                )

                print(
                    f"{model_cell} & {dataset_cell} & {metric} & "
                    f"${values_no[metric]["mean"]:.3f}\\pm{values_no[metric]["std"]:.3f}$ & ${values_with[metric]["mean"]:.3f}\\pm{values_with[metric]["std"]:.3f}$ \\\\"
                )

                model_first_row = False
                dataset_first_row = False
            print(r"\cline{2-5}")
        print(r"\hline")

    print(r"\end{tabular}")
    print(r"\end{table}")
    print()

def print_latex_tables(metric_results: dict) -> None:
    """
    Given `metric_results` structured as metric_results[model][dataset] ==
    the output of `get_metric_means` (i.e. a dict with keys
    "mean_metrics_no_stats" and "mean_metrics_with_stats"), print exactly
    three LaTeX tables total (performance, fidelity, privacy), each
    covering every model/dataset combination, with Model and Dataset as
    grouped columns (via \\multirow).

    Requires \\usepackage{multirow} in your LaTeX preamble.
    """
    _print_performance_table(metric_results)
    _print_fidelity_or_privacy_table(
        metric_results, "fidelity_metrics", "Fidelity Metrics", "fidelity_metrics"
    )
    _print_fidelity_or_privacy_table(
        metric_results, "privacy_metrics", "Privacy Metrics", "privacy_metrics"
    )

def plot_fidelity_radar(metric_results, model, save_path=None):
    models = {
        "openai/gpt-oss-120b": "gpt-oss-120b",
        "mistralai/ministral-14b-2512": "Ministral 3 14B 2512",
        "deepseek/deepseek-v4-pro": "DeepSeek v4 Pro",
        "anthropic/claude-haiku-4.5": "Claude Haiku 4.5",
    }
    metrics = {
        "ks": "KSComplement",
        "tv_complement": "TVComplement",
        "correlation_similarity": "CorrelationSimilarity",
        "contingency_similarity": "ContingencySimilarity",
        "range_coverage": "RangeCoverage",
        "statistic_similarity": "StatisticSimilarity",
    }
    colors = {"with_stats": "tab:blue", "no_stats": "tab:red"}

    stats_modes = ["with_stats", "no_stats"]
    keys = {"with_stats": "mean_metrics_with_stats", "no_stats": "mean_metrics_no_stats"}
    datasets = list(metric_results[model].keys())

    sample_key = keys[stats_modes[0]]
    fidelity_metrics = list(next(iter(metric_results[model].values()))[sample_key]["fidelity_metrics"].keys())
    fidelity_labels = [metrics.get(m, m) for m in fidelity_metrics]

    n = len(fidelity_metrics)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, axes = plt.subplots(2, 2, figsize=(12, 11), subplot_kw=dict(polar=True))
    axes = axes.flatten()

    model_label = models.get(model, model)

    for ax, dataset in zip(axes, datasets):
        for stats_mode in stats_modes:
            key = keys[stats_mode]
            metrics_dict = metric_results[model][dataset][key]["fidelity_metrics"]
            values = [
                metrics_dict[m]["mean"] if metrics_dict[m]["mean"] is not None else np.nan
                for m in fidelity_metrics
            ]
            values += values[:1]
            ax.plot(
                angles, values,
                linewidth=2,
                marker="o", markersize=4,
                label=stats_mode.replace("_", " "),
                color=colors[stats_mode],
            )
            ax.fill(angles, values, alpha=0.1, color=colors[stats_mode])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([])
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_rlabel_position(180)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(dataset, fontsize=13, pad=14)

        for angle, label in zip(angles[:-1], fidelity_labels):
            ha = "left" if 0 <= angle < np.pi / 2 or 3 * np.pi / 2 < angle <= 2 * np.pi else \
                 "right" if np.pi / 2 < angle < 3 * np.pi / 2 else "center"
            ax.text(
                angle, 1.08, label,
                fontsize=9, ha=ha, va="center",
            )

    for ax in axes[len(datasets):]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.95), fontsize=11)
    # fig.suptitle(f"{model_label} — fidelity metrics", fontsize=16, y=0.98)

    fig.subplots_adjust(wspace=0.8, hspace=0.15, top=0.88)
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig

if __name__ == "__main__":
    for dataset in DATASETS.keys():
        if dataset != "diabetes":
            validate_data_generation(
                dataset_name=dataset,
                n_splits=10
            )

    metric_results = {}

    for model in MODELS:
        metric_results[model] = {}
        for dataset in DATASETS.keys():
            if dataset != "diabetes":
                metric_results[model][dataset] = {}
                metric_results[model][dataset] = get_metric_means(
                    model_name=model,
                    dataset_name=dataset,
                    n_splits=10,
                    verbose=False
                )
        metric_results[model]["mean"] = get_overall_mean_metrics(metric_results[model])
    print(json.dumps(metric_results, indent=4))

    # print_latex_tables(metric_results)
    # for model in MODELS:
    #     fig = plot_fidelity_radar(metric_results, model=model, save_path=f"new_generation_validation\\fidelity_radar_{model.replace('/', '_')}.png")
        # plt.show()
