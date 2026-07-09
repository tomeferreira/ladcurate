import os
import json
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
    columns: dict = None,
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

    columns_without_target = {col: col_type for col, col_type in columns.items() if col != target_column}

    fidelity_metrics = calculate_fidelity_metrics(
        df_train=test_x,
        df_generated=generated_data.drop(columns=[target_column]),
        categorical_cols=get_categorical_features(test_x),
        columns=columns_without_target
    )

    privacy_metrics = calculate_privacy_metrics(
        df_train=train_x,
        df_generated=generated_data.drop(columns=[target_column]),
        df_test=test_x,
        columns=columns_without_target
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

        for model_name in MODELS:
            model_slug = _sanitize_model_name(model_name)
            run_dir_pattern = _run_dir(DATASETS[dataset_name]["log_dir"], model_slug)
            run_dir = os.path.join(run_dir_pattern, f"fold_{i + 1}")
            os.makedirs(run_dir, exist_ok=True)

            print(f"Fold {i + 1}/{n_splits} — model {model_name} — dataset {dataset_name}")

            generated_data_no_stats = None
            generated_data_with_stats = None

            for j, y_class in enumerate(np.unique(y_train)):
                pattern = {
                    "features": {
                        DATASETS[dataset_name]["target"]: y_class,
                    },
                    "occurrence": "FREQUENT",
                }

                print(f"Using model {model_name} with dataset {dataset_name} to create samples for pattern: {pattern}")

                pattern_data = train_dataset[search_pattern_helper(
                    pattern=pattern,
                    dataset=train_dataset,
                )]

                data_to_gen = len(train_dataset) // len(np.unique(y_train))

                # Without Statistics
                generated_data_no_stats_j = _generate_pattern_samples(
                    run_dir=run_dir,
                    filename=f"generated_data_no_stats_{j}.csv",
                    llm_model=model_name,
                    dataset_name=DATASETS[dataset_name]["dataset_name"],
                    context=context,
                    pattern=pattern,
                    report=(
                        "Not enough samples found to calculate statistics for pattern. "
                        "You MUST use your domain knowledge and internal statistical "
                        "patterns to synthesize data that is logical and realistic for "
                        "the given pattern"
                    ),
                    columns=list(pattern_data.columns),
                    data_to_gen=data_to_gen,
                    logger=logger,
                    temperature=1,
                    verbose=True,
                )
                generated_data_no_stats = (
                    pd.concat([generated_data_no_stats, generated_data_no_stats_j], ignore_index=True)
                    if generated_data_no_stats is not None
                    else generated_data_no_stats_j
                )

                # With Statistics

                if os.path.exists(os.path.join(run_dir, f"generated_data_with_stats_{j}.csv")):
                    generated_data_with_stats = pd.concat([
                        generated_data_with_stats,
                        pd.read_csv(os.path.join(run_dir, f"generated_data_with_stats_{j}.csv"))
                    ], ignore_index=True) if generated_data_with_stats is not None else pd.read_csv(os.path.join(run_dir, f"generated_data_with_stats_{j}.csv"))
                else:
                    numeric_features = [
                        name for name, info in columns.items() \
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
                                "min": float(col.min()),
                                "max": float(col.max()),
                                "mean": float(col.mean()),
                                "median": float(col.median()),
                                "std": float(col.std()),
                                "q25": float(col.quantile(0.25)),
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
                    corr_alerts = get_correlation_alerts(correlation_matrix, threshold=0.5)
                    stats["correlation_alerts"] = corr_alerts

                    report = json.dumps(stats)

                    generated_data_with_stats_j = _generate_pattern_samples(
                        run_dir=run_dir,
                        filename=f"generated_data_with_stats_{j}.csv",
                        llm_model=model_name,
                        dataset_name=DATASETS[dataset_name]["dataset_name"],
                        context=context,
                        pattern=pattern,
                        report=report,
                        columns=list(pattern_data.columns),
                        data_to_gen=data_to_gen,
                        logger=logger,
                        temperature=1,
                        verbose=True,
                    )
                    generated_data_with_stats = (
                        pd.concat([generated_data_with_stats, generated_data_with_stats_j], ignore_index=True)
                        if generated_data_with_stats is not None
                        else generated_data_with_stats_j
                    )

            # Metrics — no stats
            metrics_path = os.path.join(run_dir, f"metrics_no_stats_{i}.json")
            # if os.path.exists(metrics_path):
            #     with open(metrics_path, "r", encoding="utf-8") as f:
            #         metrics_no_stats = json.load(f)
            # else:
            metrics_no_stats = _get_metrics_for_generated_data(
                generated_data=generated_data_no_stats,
                train_x=x_train,
                test_x=x_test,
                test_y=y_test,
                target_column=DATASETS[dataset_name]["target"],
                fold_preprocessing=fold_preprocessing,
                real_baseline_metrics=real_baseline_metrics,
                columns=columns
            )
    
            _save_json(metrics_no_stats, run_dir, f"metrics_no_stats_{i}.json")

            # Statistics for the data with statistics
            # if os.path.exists(os.path.join(run_dir, f"metrics_with_stats_{i}.json")):
            #     with open(os.path.join(run_dir, f"metrics_with_stats_{i}.json"), "r", encoding="utf-8") as f:
            #         metrics_with_stats = json.load(f)
            # else:
            metrics_with_stats = _get_metrics_for_generated_data(
                generated_data=generated_data_with_stats,
                train_x=x_train,
                test_x=x_test,
                test_y=y_test,
                target_column=DATASETS[dataset_name]["target"],
                fold_preprocessing=fold_preprocessing,
                real_baseline_metrics=real_baseline_metrics,
                columns=columns
            )
            _save_json(metrics_with_stats, run_dir, f"metrics_with_stats_{i}.json")

    return

if __name__ == "__main__":
    for dataset in DATASETS.keys():
        if dataset != "diabetes":
            validate_data_generation(
                dataset_name=dataset,
                n_splits=10
            )
