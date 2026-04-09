import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from typeguard import typechecked
from datetime import datetime

from src.curatedata.data_issues.imputation.custom_techniques.gain_wrapper import WrapperGAIN
from src.curatedata.plotting.plot import pareto_curve, performance_comparison
from src.curatedata.utils.preprocessing import normalize, preprocess_data, one_hot_encode, apply_types, split_data
from src.curatedata.utils.missing_data_generation import multivariate_md_generation
from src.curatedata.utils.evaluate import evaluate_classification
from src.curatedata.utils.load_data import load_dataset
from src.curatedata.data_issues.imputation.imputation import impute_missing_values
from src.curatedata.utils.helpers import get_categorical_features, get_numeric_features

N_JOBS = 6

def _reverse_one_hot_encode(
        df: pd.DataFrame,
        encoder: OneHotEncoder,
        original_columns: list[str]
    ) -> pd.DataFrame:
    if not original_columns:
        return df
    
    df = df.copy()
    full_encoded_cols = encoder.get_feature_names_out(original_columns).tolist()
    missing_sentinel_cols = [c for c in full_encoded_cols if c not in df.columns]

    for col in missing_sentinel_cols:
        df[col] = 0.0

    encoded_data = df[full_encoded_cols].to_numpy()
    decoded = encoder.inverse_transform(encoded_data)

    df = df.drop(columns=full_encoded_cols)
    for i, col in enumerate(original_columns):
        df[col] = decoded[:, i]

    return df

def _denormalize(
        df: pd.DataFrame,
        scaler: MinMaxScaler,
        numerical_features: list[str]
    ) -> pd.DataFrame:
    df = df.copy()
    df[numerical_features] = scaler.inverse_transform(df[numerical_features])
    return df

def avg_classification_metric_per_imputer(results, dataset, metric):
    imputer_scores = {}

    for run in results[dataset].values():
        for fold in run.values():
            for imputer_name, classifiers in fold["classification"].items():
                # Skip entries where the imputer produced an error marker
                if not isinstance(classifiers, dict) or "error" in classifiers:
                    continue
                if imputer_name not in imputer_scores:
                    imputer_scores[imputer_name] = []
                for classifier_scores in classifiers.values():
                    if isinstance(classifier_scores, dict) and metric in classifier_scores:
                        imputer_scores[imputer_name].append(classifier_scores[metric])

    return {imputer: np.mean(scores) for imputer, scores in imputer_scores.items()}

def avg_error_metric_per_imputer(results, dataset, metric):
    imputer_scores = {}

    for run in results[dataset].values():
        for fold in run.values():
            for imputer, metrics in fold["error"].items():
                if imputer == "Deletion":
                    continue
                if imputer not in imputer_scores:
                    imputer_scores[imputer] = []
                if isinstance(metrics, dict) and metric in metrics and isinstance(metrics[metric], (int, float)):
                    imputer_scores[imputer].append(metrics[metric])

    if not imputer_scores:
        return {}
    return {imputer: np.mean(scores) for imputer, scores in imputer_scores.items()}

def save_data(df: pd.DataFrame, name: str, save_path: str) -> None:
    os.makedirs(save_path, exist_ok=True)
    path = os.path.join(save_path,f'{name}.csv')
    df.to_csv(path, index=False)
    return

@typechecked
def run_experiment(
        number_of_runs: int,
        missing_mechanism: str,
        missing_rate: int,
        imputers: dict,
        classifiers: dict,
        output_path: str
    ) -> None:

    save_path = os.path.join(output_path, f"run_{datetime.now().strftime('y%Y-m%m-d%d_h%H-m%M')}")
    data_save_path = os.path.join(save_path, "data")
    os.makedirs(save_path, exist_ok=True)

    experiment_results = {}
    summary_results = {
        "missing_mechanism": missing_mechanism,
        "missing_rate": missing_rate,
        "imputers": {
            name: imputer.get_params() if imputer is not None else "Deletion"
            for name, imputer in imputers.items()
        },
        "classifiers": {
            name: classifier.get_params()
            for name, classifier in classifiers.items()
        }
    }
    for imputer_name, imputer in imputers.items():
        if imputer is not None:
            summary_results["imputers"][imputer_name] = str(imputer.get_params())
    for classifier_name, classifier in classifiers.items():
        summary_results["classifiers"][classifier_name] = classifier.get_params()

    for dataset in os.listdir("datasets"):

        dataset_name = dataset.split(".")[0]

        if dataset_name in ["liver"]:
            continue

        dataset_data_save_path = os.path.join(data_save_path, dataset_name)
        os.makedirs(dataset_data_save_path, exist_ok=True)

        experiment_results[dataset] = {}
        summary_results[dataset] = {}

        print(f"Running dataset: {dataset_name}")

        df_general = load_dataset("datasets/" + dataset)

        x, y = preprocess_data(df_general)
        categorical_features = get_categorical_features(x)
        numerical_features = get_numeric_features(x)

        for i in range(number_of_runs):

            run_data_save_path = os.path.join(dataset_data_save_path, f"run_{i}")
            os.makedirs(run_data_save_path, exist_ok=True)

            experiment_results[dataset][f"run_{i}"] = {}

            ### Stratified K-Fold Cross Validation ###

            skf = StratifiedKFold(n_splits=5)

            for l, (train_index, test_index) in enumerate(skf.split(x, y)):
                print(f"Run {i}, Fold {l}")
                experiment_results[dataset][f"run_{i}"][f"fold_{l}"] = {}
                experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["classification"] = {}
                experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["error"] = {}

                x_train_original, x_test_original, y_train_original, y_test_original = split_data(x, y, train_index, test_index)

                save_data(pd.concat([x_test_original, y_test_original], axis=1),
                          f"x_test_fold_{l}_original",
                          run_data_save_path)

                x_train_missing, pairs = multivariate_md_generation(x_train_original,
                                                             y_train_original.copy(),
                                                             method=missing_mechanism,
                                                             missing_rate=missing_rate)
                x_test_missing, _ = multivariate_md_generation(x_test_original,
                                                            y_test_original.copy(),
                                                            method=missing_mechanism,
                                                            missing_rate=missing_rate,
                                                            column_pairs=pairs)

                save_data(pd.concat([x_train_missing, y_train_original], axis=1),
                          f"x_train_fold_{l}_missing",
                          run_data_save_path)
                save_data(pd.concat([x_test_missing, y_test_original], axis=1),
                          f"x_test_fold_{l}_missing",
                          run_data_save_path)

                x_train_encoded, encoded_columns, encoder = one_hot_encode(
                                                                x_train_missing,
                                                                categorical_features
                                                            )
                x_test_encoded, _, _ = one_hot_encode(
                                        x_test_missing,
                                        categorical_features,
                                        encoder=encoder
                                    )

                del x_train_missing, x_test_missing

                dtypes_to_cast = {col: "Float64" if col not in encoded_columns else "Int64" for col in x_train_encoded.columns}

                x_train = x_train_encoded.copy()
                x_test = x_test_encoded.copy()
                y_train = y_train_original.copy()
                y_test = y_test_original.copy()

                del x_train_encoded, x_test_encoded, y_train_original, y_test_original

                ### Normalize data ###

                x_train_normalized, scaler = normalize(x_train, numerical_features)

                x_test_normalized_helper = scaler.transform(x_test[numerical_features])
                x_test_normalized = pd.concat([
                                        x_test.drop(columns=numerical_features),
                                        pd.DataFrame(x_test_normalized_helper, columns=numerical_features, index=x_test.index)
                                    ], axis=1)

                save_data(pd.concat([x_train_normalized, y_train], axis=1),
                          f"x_train_fold_{l}_normalized",
                          run_data_save_path)
                save_data(pd.concat([x_test_normalized, y_test], axis=1),
                          f"x_test_fold_{l}_normalized",
                          run_data_save_path)

                ### Impute missing values ###

                data = impute_missing_values(imputers = {
                                                "MICE": IterativeImputer(),
                                                "GAIN": WrapperGAIN(),
                                                "missForest": IterativeImputer(estimator=RandomForestRegressor(n_jobs=N_JOBS)),
                                                "kNN": KNNImputer(),
                                                "Mean Imputation": SimpleImputer(strategy="mean"),
                                                "Deletion": None
                                            },
                                             x_train = x_train_normalized,
                                             x_test = x_test_normalized,
                                             y_train = y_train,
                                             y_test = y_test)

                for imputer_name, (x_train_imputed, x_test_imputed, y_train_impute, y_test_impute) in data.items():
                    print(f"Evaluating imputer: {imputer_name}")
                    experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["classification"][imputer_name] = {}
                    experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["error"][imputer_name] = {}

                    x_train_imputed = apply_types(x_train_imputed, dtypes_to_cast)
                    x_test_imputed = apply_types(x_test_imputed, dtypes_to_cast)

                    save_data(pd.concat([x_train_imputed, y_train_impute], axis=1),
                              f"x_train_fold_{l}_imputed_{imputer_name}",
                              run_data_save_path)
                    save_data(pd.concat([x_test_imputed, y_test_impute], axis=1),
                              f"x_test_fold_{l}_imputed_{imputer_name}",
                              run_data_save_path)

                    ### Evaluate classification performance ###

                    # Change column names so there is no problem with XGBoost and [ characters
                    columns = []
                    for j,col in enumerate(x_train_imputed.columns):
                        if (x_train_imputed[col].dtype == "object" or
                             (pd.api.types.is_integer_dtype(x_train_imputed[col]) and
                             x_train_imputed[col].nunique() <= 5)):
                            columns.append("cat_" + str(j))
                        else:
                            columns.append("cont_"+ str(j))
                    train_cols = x_train_imputed.columns
                    test_cols = x_test_imputed.columns
                    x_train_imputed.columns = columns
                    x_test_imputed.columns = columns

                    # If delition removed all rows or all but one class,
                    # skip evaluation and record an error.
                    if x_train_imputed.shape[0] == 0 or y_train_impute.nunique() < 2:
                        print(f"Skipping classifiers for imputer {imputer_name}: insufficient training data/classes")
                        experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["classification"][imputer_name] = {"error": "Insufficient training data or single class after imputation"}
                    else:
                        try:
                            scores = evaluate_classification(
                                classifiers={
                                                "XGBoost": XGBClassifier(
                                                    n_jobs=N_JOBS
                                                ),
                                                "Random Forest": RandomForestClassifier(n_jobs=N_JOBS),
                                                "SVC": SVC(max_iter=100000000,probability=True),
                                                "Logistic Regression": LogisticRegression(),
                                                "kNN": KNeighborsClassifier(n_jobs=N_JOBS)
                                            },
                                x_train=x_train_imputed,
                                x_test=x_test_imputed,
                                y_train=y_train_impute,
                                y_test=y_test_impute
                            )
                            experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["classification"][imputer_name] = scores

                        except Exception as e:
                            print(f"Error evaluating classifiers for imputer {imputer_name} on dataset {dataset_name}, run {i}, fold {l}: {e}")
                            experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["classification"][imputer_name] = {"error": str(e)}

                    x_train_imputed.columns = train_cols
                    x_test_imputed.columns = test_cols
                    ### Evaluate imputation quality ###

                    if imputer_name != "Deletion":

                        x_test_denorm = _denormalize(x_test_imputed, scaler, numerical_features)
                        x_test_denorm = _reverse_one_hot_encode(x_test_denorm, encoder, categorical_features)

                        x_test_denorm = x_test_denorm[x_test_original.columns]

                        save_data(pd.concat([x_test_denorm, y_test_impute], axis=1),
                                  f"x_test_fold_{l}_imputed_{imputer_name}_denormalized",
                                  run_data_save_path)
                        if len(numerical_features) > 0:
                            mae_score = mean_absolute_error(
                                x_test_denorm[numerical_features], 
                                x_test_original[numerical_features]
                            )
                            experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["error"][imputer_name]["mae"] = round(mae_score, 4)
                        else:
                            experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["error"][imputer_name]["mae"] = None

                        if len(categorical_features) > 0:
                            for col in categorical_features:
                                x_test_denorm[col] = pd.to_numeric(x_test_denorm[col], errors='coerce').astype('Int64')
                                x_test_original[col] = x_test_original[col].astype('Int64')
                            cat_accuracy = (x_test_denorm[categorical_features] == x_test_original[categorical_features]).mean().mean()
                            experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["error"][imputer_name]["cat_accuracy"] = round(cat_accuracy, 4)
                        else:
                            experiment_results[dataset][f"run_{i}"][f"fold_{l}"]["error"][imputer_name]["cat_accuracy"] = None

        classification_averages = avg_classification_metric_per_imputer(
                                    experiment_results,
                                    dataset,
                                    "f1"
                                )
        summary_results[dataset]["classification_averages"] = classification_averages
        print(f"Averages for dataset {dataset}: {classification_averages}")
        error_averages = avg_error_metric_per_imputer(
                            experiment_results,
                            dataset,
                            "mae"
                        )
        summary_results[dataset]["mae_error_averages"] = error_averages
        print(f"Error Averages for dataset {dataset}: {error_averages}")
        cat_error_averages = avg_error_metric_per_imputer(
                            experiment_results,
                            dataset,
                            "cat_accuracy"
                        )
        summary_results[dataset]["cat_error_averages"] = cat_error_averages
        print(f"Cat Error Averages for dataset {dataset}: {cat_error_averages}")

        fig = performance_comparison(classification_averages, "Imputation Method", "Average F1 Score")
        fig.write_image(f"{save_path}/{dataset_name}_performance_comparison.png")

        fig = pareto_curve(error_averages, "Imputation Method", "MAE Score")
        fig.write_image(f"{save_path}/{dataset_name}_pareto_curve.png")

        with open(f"{save_path}/{dataset_name}_results.json", "w", encoding="utf-8") as f:
            json.dump(experiment_results[dataset], f, indent=4)
        experiment_results.pop(dataset)
        with open(f"{save_path}/summary_results.json", "w", encoding="utf-8") as f:
            json.dump(summary_results, f, indent=4)


def test_run():

    for mechanism in ["MNAR"]:#, "MAR", "MNAR"]:
        for rate in [5, 10, 20, 30]: # [5, 10, 20, 30]:
            print(f"Running mechanism: {mechanism}, rate: {rate}")
            run_experiment(number_of_runs=10,
                           missing_mechanism=mechanism,
                           missing_rate=rate,
                           imputers = {
                                        "MICE": IterativeImputer(),
                                        "GAIN": WrapperGAIN(),
                                        "missForest": IterativeImputer(estimator=RandomForestRegressor(n_jobs=N_JOBS)),
                                        "kNN": KNNImputer(),
                                        "Mean Imputation": SimpleImputer(strategy="mean"),
                                        "Deletion": None
                                    },
                            classifiers={
                                        "XGBoost": XGBClassifier(n_jobs=N_JOBS),
                                        "Random Forest": RandomForestClassifier(n_jobs=N_JOBS),
                                        "SVC": SVC(max_iter=100000000,probability=True),
                                        "Logistic Regression": LogisticRegression(),
                                        "kNN": KNeighborsClassifier(n_jobs=N_JOBS)
                                    },
                            output_path = "output"
                            )

    return

if __name__ == "__main__":
    test_run()
